using System.Text.Json.Nodes;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Core.Access;
using ServeurIa.Core.Scheduling;
using ServeurIa.Modules.Llm.Engine;
using ServeurIa.Modules.Llm.Http;

namespace ServeurIa.Modules.Llm.Anthropic;

/// <summary><c>POST /v1/messages</c> and <c>POST /v1/messages/count_tokens</c>. The <c>anthropic-version</c> header is accepted, not enforced.</summary>
public static class AnthropicEndpoints
{
    public static void Map(RouteGroupBuilder v1)
    {
        v1.MapPost("/messages", MessagesAsync);
        v1.MapPost("/messages/count_tokens", CountTokensAsync);
    }

    private static Task MessagesAsync(HttpContext context, AnthropicTranslator translator, LlmGateway gateway, ICurrentAccount account) =>
        ApiPipeline.RunAsync(context, Provider.Anthropic, async ct =>
        {
            var body = await ApiPipeline.ReadAsync<MessagesRequest>(context);
            var model = RequireModel(body.Model);
            var request = await translator.ToGenerateAsync(body, requireMaxTokens: true, ct);
            await using var session = await gateway.OpenAsync(model, account.AccountId!.Value, WorkPriority.Interactive, ct);
            if (session.Route.EngineId == "inkling")
            {
                request.ReasoningEffort = "max";
            }

            var id = AnthropicResponses.NewId();

            if (body.Stream != true)
            {
                var result = await LlmGateway.CollectAsync(session.GenerateAsync(request, ct));
                await context.Response.WriteAsJsonAsync(AnthropicResponses.Message(id, model, result), ct);
                return;
            }

            var sse = new SseWriter(context.Response);
            await sse.StartAsync();
            try
            {
                await StreamAsync(sse, session.GenerateAsync(request, ct), id, model, ct);
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                await ApiPipeline.StreamErrorAsync(context, sse, Provider.Anthropic, e);
            }
        });

    private static Task CountTokensAsync(HttpContext context, AnthropicTranslator translator, LlmGateway gateway, ICurrentAccount account) =>
        ApiPipeline.RunAsync(context, Provider.Anthropic, async ct =>
        {
            var body = await ApiPipeline.ReadAsync<MessagesRequest>(context);
            var model = RequireModel(body.Model);
            var request = await translator.ToGenerateAsync(body, requireMaxTokens: false, ct);
            await using var session = await gateway.OpenAsync(model, account.AccountId!.Value, WorkPriority.Interactive, ct);
            var count = new CountTokensRequest();
            count.Messages.AddRange(request.Messages);
            count.Tools.AddRange(request.Tools);
            await context.Response.WriteAsJsonAsync(new JsonObject { ["input_tokens"] = await session.CountTokensAsync(count, ct) }, ct);
        });

    /// <summary>
    /// One content block is open at a time: a change of kind (thinking, text, tool call) or of tool-call index closes it
    /// and opens the next, as the Anthropic API does.
    /// </summary>
    private static async Task StreamAsync(SseWriter sse, IAsyncEnumerable<GenerateChunk> chunks, string id, string model, CancellationToken ct)
    {
        Task Send(JsonObject data) => sse.SendAsync(data, (string)data["type"]!, ct);

        await Send(AnthropicResponses.MessageStart(id, model));
        var index = -1;
        string? open = null; // "thinking" | "text" | "tool:<index>"
        Finish? finish = null;

        async Task EnsureAsync(string kind, JsonObject block)
        {
            if (open == kind)
            {
                return;
            }

            if (open is not null)
            {
                await Send(AnthropicResponses.BlockStop(index));
            }

            index++;
            open = kind;
            await Send(AnthropicResponses.BlockStart(index, block));
        }

        await foreach (var chunk in chunks)
        {
            switch (chunk.ChunkCase)
            {
                case GenerateChunk.ChunkOneofCase.ReasoningDelta:
                    await EnsureAsync("thinking", new JsonObject { ["type"] = "thinking", ["thinking"] = "", ["signature"] = "" });
                    await Send(AnthropicResponses.BlockDelta(index, new JsonObject { ["type"] = "thinking_delta", ["thinking"] = chunk.ReasoningDelta }));
                    break;
                case GenerateChunk.ChunkOneofCase.TextDelta:
                    await EnsureAsync("text", new JsonObject { ["type"] = "text", ["text"] = "" });
                    await Send(AnthropicResponses.BlockDelta(index, new JsonObject { ["type"] = "text_delta", ["text"] = chunk.TextDelta }));
                    break;
                case GenerateChunk.ChunkOneofCase.ToolCall:
                    var call = chunk.ToolCall;
                    await EnsureAsync(
                        $"tool:{call.Index}",
                        new JsonObject { ["type"] = "tool_use", ["id"] = call.Id.Length > 0 ? call.Id : $"toolu_{call.Index}", ["name"] = call.Name, ["input"] = new JsonObject() });
                    if (call.ArgumentsDelta.Length > 0)
                    {
                        await Send(AnthropicResponses.BlockDelta(index, new JsonObject { ["type"] = "input_json_delta", ["partial_json"] = call.ArgumentsDelta }));
                    }

                    break;
                case GenerateChunk.ChunkOneofCase.Finish:
                    finish = chunk.Finish;
                    break;
            }
        }

        var done = LlmGateway.RequireFinish(finish);
        if (open is not null)
        {
            await Send(AnthropicResponses.BlockStop(index));
        }

        await Send(AnthropicResponses.MessageDelta(done.Reason, done.Usage ?? new Usage()));
        await Send(new JsonObject { ["type"] = "message_stop" });
    }

    private static string RequireModel(string? model) =>
        string.IsNullOrWhiteSpace(model) ? throw LlmApiException.BadRequest("model: field required.") : model;
}

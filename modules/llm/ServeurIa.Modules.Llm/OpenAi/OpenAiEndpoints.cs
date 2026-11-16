using System.Text.Json.Nodes;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Core.Access;
using ServeurIa.Core.Scheduling;
using ServeurIa.Modules.Llm.Engine;
using ServeurIa.Modules.Llm.Http;

namespace ServeurIa.Modules.Llm.OpenAi;

/// <summary><c>POST /v1/chat/completions</c> and <c>POST /v1/completions</c>.</summary>
public static class OpenAiEndpoints
{
    public static void Map(RouteGroupBuilder v1)
    {
        v1.MapPost("/chat/completions", ChatAsync);
        v1.MapPost("/completions", CompletionAsync);
    }

    private static Task ChatAsync(HttpContext context, OpenAiTranslator translator, LlmGateway gateway, ICurrentAccount account) =>
        ApiPipeline.RunAsync(context, Provider.OpenAi, async ct =>
        {
            var body = await ApiPipeline.ReadAsync<ChatRequest>(context);
            var model = RequireModel(body.Model);
            var request = await translator.ToGenerateAsync(body, ct);
            await using var session = await gateway.OpenAsync(model, account.AccountId!.Value, WorkPriority.Interactive, ct);
            var id = OpenAiResponses.NewId("chatcmpl");
            var created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

            if (body.Stream != true)
            {
                var result = await LlmGateway.CollectAsync(session.GenerateAsync(request, ct));
                await context.Response.WriteAsJsonAsync(OpenAiResponses.Chat(id, created, model, result), ct);
                return;
            }

            var sse = new SseWriter(context.Response);
            await sse.StartAsync();
            try
            {
                await StreamChatAsync(sse, session.GenerateAsync(request, ct), id, created, model, body.StreamOptions?.IncludeUsage == true, ct);
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                await ApiPipeline.StreamErrorAsync(context, sse, Provider.OpenAi, e);
            }
        });

    private static async Task StreamChatAsync(SseWriter sse, IAsyncEnumerable<GenerateChunk> chunks, string id, long created, string model, bool includeUsage, CancellationToken ct)
    {
        Task Send(JsonObject delta, string? finish = null) => sse.SendAsync(OpenAiResponses.ChatChunk(id, created, model, delta, finish), null, ct);

        await Send(new JsonObject { ["role"] = "assistant", ["content"] = "" });
        Finish? finish = null;
        await foreach (var chunk in chunks)
        {
            switch (chunk.ChunkCase)
            {
                case GenerateChunk.ChunkOneofCase.TextDelta:
                    await Send(new JsonObject { ["content"] = chunk.TextDelta });
                    break;
                case GenerateChunk.ChunkOneofCase.ReasoningDelta:
                    await Send(new JsonObject { ["reasoning_content"] = chunk.ReasoningDelta });
                    break;
                case GenerateChunk.ChunkOneofCase.ToolCall:
                    await Send(OpenAiResponses.ToolCallDelta(chunk.ToolCall));
                    break;
                case GenerateChunk.ChunkOneofCase.Finish:
                    finish = chunk.Finish;
                    break;
            }
        }

        var done = LlmGateway.RequireFinish(finish);
        await Send(new JsonObject(), OpenAiResponses.FinishName(done.Reason));
        if (includeUsage)
        {
            await sse.SendAsync(OpenAiResponses.UsageChunk(id, created, model, done.Usage ?? new Usage()), null, ct);
        }

        await sse.SendRawAsync("[DONE]", null, ct);
    }

    private static Task CompletionAsync(HttpContext context, LlmGateway gateway, ICurrentAccount account) =>
        ApiPipeline.RunAsync(context, Provider.OpenAi, async ct =>
        {
            var body = await ApiPipeline.ReadAsync<CompletionRequest>(context);
            var model = RequireModel(body.Model);
            var request = OpenAiTranslator.ToGenerate(body);
            await using var session = await gateway.OpenAsync(model, account.AccountId!.Value, WorkPriority.Interactive, ct);
            var id = OpenAiResponses.NewId("cmpl");
            var created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();

            if (body.Stream != true)
            {
                var result = await LlmGateway.CollectAsync(session.GenerateAsync(request, ct));
                await context.Response.WriteAsJsonAsync(
                    OpenAiResponses.Completion(id, created, model, result.Text, OpenAiResponses.FinishName(result.Reason), result.Usage),
                    ct);
                return;
            }

            var sse = new SseWriter(context.Response);
            await sse.StartAsync();
            try
            {
                Finish? finish = null;
                await foreach (var chunk in session.GenerateAsync(request, ct))
                {
                    if (chunk.ChunkCase == GenerateChunk.ChunkOneofCase.TextDelta)
                    {
                        await sse.SendAsync(OpenAiResponses.Completion(id, created, model, chunk.TextDelta, null, null), null, ct);
                    }
                    else if (chunk.ChunkCase == GenerateChunk.ChunkOneofCase.Finish)
                    {
                        finish = chunk.Finish;
                    }
                }

                var done = LlmGateway.RequireFinish(finish);
                await sse.SendAsync(OpenAiResponses.Completion(id, created, model, "", OpenAiResponses.FinishName(done.Reason), body.StreamOptions?.IncludeUsage == true ? done.Usage : null), null, ct);
                await sse.SendRawAsync("[DONE]", null, ct);
            }
            catch (Exception e) when (e is not OperationCanceledException)
            {
                await ApiPipeline.StreamErrorAsync(context, sse, Provider.OpenAi, e);
            }
        });

    private static string RequireModel(string? model) =>
        string.IsNullOrWhiteSpace(model) ? throw LlmApiException.BadRequest("You must provide a model parameter.", "model") : model;
}

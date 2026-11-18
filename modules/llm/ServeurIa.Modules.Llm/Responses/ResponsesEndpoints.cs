using System.Text.Json.Nodes;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Core.Access;
using ServeurIa.Core.Scheduling;
using ServeurIa.Core.Settings;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Llm.Engine;
using ServeurIa.Modules.Llm.Http;

namespace ServeurIa.Modules.Llm.Responses;

/// <summary>
/// The OpenAI Responses API, enough for Codex: <c>POST /v1/responses</c> (JSON or the Responses SSE stream), <c>GET</c>, <c>DELETE</c> and
/// <c>POST .../cancel</c> of <c>/v1/responses/{id}</c>, <c>previous_response_id</c> chaining and <c>store</c> (default true).
/// Not supported: <c>background</c>, tools other than functions, structured output formats.
/// </summary>
public static class ResponsesEndpoints
{
    public static void Map(RouteGroupBuilder v1)
    {
        v1.MapPost("/responses", CreateAsync);
        v1.MapGet("/responses/{id}", GetAsync);
        v1.MapDelete("/responses/{id}", DeleteAsync);
        v1.MapPost("/responses/{id}/cancel", CancelAsync);
    }

    private static Task CreateAsync(
        HttpContext context,
        ResponsesTranslator translator,
        LlmGateway gateway,
        ICurrentAccount account,
        BrainDbContext db,
        ISettingsStore settings,
        TimeProvider time,
        ResponseRegistry registry) =>
        ApiPipeline.RunAsync(context, Provider.OpenAi, async ct =>
        {
            var body = await ApiPipeline.ReadAsync<ResponsesRequest>(context);
            var model = string.IsNullOrWhiteSpace(body.Model) ? throw LlmApiException.BadRequest("You must provide a model parameter.", "model") : body.Model;
            if (body.Background == true)
            {
                throw LlmApiException.BadRequest("'background' responses are not supported: the request is served while the connection is open.", "background");
            }

            var accountId = account.AccountId!.Value;
            var history = string.IsNullOrEmpty(body.PreviousResponseId) ? [] : await ResponseStore.HistoryAsync(db, body.PreviousResponseId, time, ct);
            var (request, items) = await translator.ToGenerateAsync(body, history, ct);
            await using var session = await gateway.OpenAsync(model, accountId, WorkPriority.Interactive, ct);

            var store = body.Store != false;
            var run = new ResponseRun(ResponseRun.NewId("resp"), model, time.GetUtcNow().ToUnixTimeSeconds(), Echo(body, store));
            using var running = registry.Begin(run, accountId, ct);

            var streaming = body.Stream == true;
            SseWriter? sse = streaming ? new SseWriter(context.Response) : null;
            async Task EmitAsync(IReadOnlyList<JsonObject> events)
            {
                foreach (var data in events)
                {
                    await sse!.SendAsync(data, (string)data["type"]!, ct);
                }
            }

            if (sse is not null)
            {
                await sse.StartAsync();
                await EmitAsync(run.Start());
            }

            IReadOnlyList<JsonObject> last;
            try
            {
                Finish? finish = null;
                await foreach (var chunk in session.GenerateAsync(request, running.Token))
                {
                    if (chunk.ChunkCase == GenerateChunk.ChunkOneofCase.Finish)
                    {
                        finish = chunk.Finish;
                    }
                    else if (sse is not null)
                    {
                        await EmitAsync(run.Accept(chunk));
                    }
                    else
                    {
                        run.Accept(chunk);
                    }
                }

                last = run.Complete(LlmGateway.RequireFinish(finish));
            }
            catch (Exception) when (running.Cancelled && !ct.IsCancellationRequested)
            {
                // Cancelled from another connection: the engine call ends as a cancelled RPC or as a cancelled token, whichever it sees first.
                run.Cancel();
                last = [];
            }
            catch (Exception e) when (streaming && e is not OperationCanceledException)
            {
                // The stream began: the status is sent, so the failure travels as an event.
                var error = LlmApiException.From(e);
                if (e is not LlmApiException)
                {
                    Log(context).LogWarning(e, "Responses stream failed");
                }

                last = run.Fail(error.Code ?? "server_error", error.Message);
            }

            if (store)
            {
                try
                {
                    // Before the closing event: a client that reads "completed" may ask for the response at once.
                    await ResponseStore.SaveAsync(db, settings, time, accountId, run, items, ct);
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    Log(context).LogWarning(e, "A response could not be stored");
                }
            }

            if (sse is not null)
            {
                await EmitAsync(last);
            }
            else
            {
                await context.Response.WriteAsJsonAsync(run.Final, ct);
            }
        });

    private static Task GetAsync(string id, HttpContext context, BrainDbContext db, ICurrentAccount account, ResponseRegistry registry, TimeProvider time) =>
        ApiPipeline.RunAsync(context, Provider.OpenAi, async ct =>
        {
            if (registry.Find(id, account.AccountId!.Value) is { } running)
            {
                await context.Response.WriteAsJsonAsync(running.Run.Snapshot(), ct);
                return;
            }

            var stored = await ResponseStore.FindAsync(db, id, time, ct) ?? throw NotFound(id);
            context.Response.ContentType = "application/json";
            await context.Response.WriteAsync(stored.ResponseJson, ct);
        });

    private static Task DeleteAsync(string id, HttpContext context, BrainDbContext db, TimeProvider time) =>
        ApiPipeline.RunAsync(context, Provider.OpenAi, async ct =>
        {
            var now = time.GetUtcNow();
            if (await db.Set<StoredResponse>().Where(r => r.Id == id && r.ExpiresAt > now).ExecuteDeleteAsync(ct) == 0)
            {
                throw NotFound(id);
            }

            await context.Response.WriteAsJsonAsync(new JsonObject { ["id"] = id, ["object"] = "response", ["deleted"] = true }, ct);
        });

    /// <summary>Cancels a response still being generated (started on another connection). A finished one cannot be cancelled.</summary>
    private static Task CancelAsync(string id, HttpContext context, BrainDbContext db, ICurrentAccount account, ResponseRegistry registry, TimeProvider time) =>
        ApiPipeline.RunAsync(context, Provider.OpenAi, async ct =>
        {
            if (registry.Find(id, account.AccountId!.Value) is { } running)
            {
                running.Cancel();
                await context.Response.WriteAsJsonAsync(running.Run.Snapshot("cancelled"), ct);
                return;
            }

            _ = await ResponseStore.FindAsync(db, id, time, ct) ?? throw NotFound(id);
            throw LlmApiException.BadRequest("Only a response that is still being generated can be cancelled.");
        });

    private static LlmApiException NotFound(string id) => new(StatusCodes.Status404NotFound, $"Response with id '{id}' not found.");

    private static ILogger Log(HttpContext context) => context.RequestServices.GetRequiredService<ILoggerFactory>().CreateLogger("ServeurIa.Modules.Llm");

    /// <summary>The request fields a response repeats, as the OpenAI API does.</summary>
    private static JsonObject Echo(ResponsesRequest b, bool store) => new()
    {
        ["instructions"] = b.Instructions,
        ["max_output_tokens"] = b.MaxOutputTokens,
        ["parallel_tool_calls"] = b.ParallelToolCalls ?? true,
        ["previous_response_id"] = b.PreviousResponseId,
        ["reasoning"] = new JsonObject { ["effort"] = b.Reasoning?.Effort, ["summary"] = b.Reasoning?.Summary },
        ["store"] = store,
        ["temperature"] = b.Temperature ?? 1.0,
        ["text"] = new JsonObject { ["format"] = new JsonObject { ["type"] = "text" } },
        ["tool_choice"] = b.ToolChoice is { } choice ? JsonNode.Parse(choice.GetRawText()) : "auto",
        ["tools"] = new JsonArray([.. (b.Tools ?? []).Select(t => JsonNode.Parse(t.GetRawText()))]),
        ["top_p"] = b.TopP ?? 1.0,
        ["truncation"] = "disabled",
        ["user"] = b.User,
        ["metadata"] = b.Metadata is { ValueKind: System.Text.Json.JsonValueKind.Object } metadata ? JsonNode.Parse(metadata.GetRawText()) : new JsonObject(),
    };
}

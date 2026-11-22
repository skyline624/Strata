using System.Text.Json;
using System.Text.RegularExpressions;
using Grpc.Core;
using ServeurIa.Contracts.Engine.V1;
using ServeurIa.Contracts.Llm.V1;
using ServeurIa.Engine.Sdk;
using LlmGrpc = ServeurIa.Contracts.Llm.V1.Llm;

namespace ServeurIa.FakeEngine;

/// <summary>
/// Deterministic LLM: echoes the last user message word by word. Two directives in the last user message change that:
/// <c>&lt;reply&gt;text&lt;/reply&gt;</c> answers with <c>text</c> instead of the echo, and <c>[fake:request]</c> answers with a JSON
/// description of the request received (temperature, stop, reasoning effort, system text, images).
/// </summary>
internal sealed partial class FakeLlmService(EngineStateTracker state) : LlmGrpc.LlmBase
{
    public const string ModelId = "fake-llm";

    private int _cancelled;

    public override async Task Generate(GenerateRequest request, IServerStreamWriter<GenerateChunk> responseStream, ServerCallContext context)
    {
        var ct = context.CancellationToken;
        var tokenDelay = FakeEnv.Int("FAKE_ENGINE_TOKEN_DELAY_MS", 0);
        var text = LastUserText(request.Messages);
        var deltas = new List<GenerateChunk>();

        if (request.ReasoningEffort.Length > 0)
        {
            deltas.Add(new GenerateChunk { ReasoningDelta = $"thinking ({request.ReasoningEffort})" });
        }

        var words = Reply(request, text).Split(' ', StringSplitOptions.RemoveEmptyEntries);
        deltas.AddRange(words.Select((w, i) => new GenerateChunk { TextDelta = i == 0 ? w : " " + w }));

        var toolName = request.Tools.Select(t => t.Name).FirstOrDefault(n => text.Contains($"call:{n}", StringComparison.Ordinal));
        if (toolName is not null)
        {
            deltas.Add(new GenerateChunk { ToolCall = new ToolCallDelta { Index = 0, Id = "call_0", Name = toolName, ArgumentsDelta = "{}" } });
        }

        var reason = toolName is not null ? FinishReason.ToolCalls : FinishReason.Stop;
        var sent = 0;
        try
        {
            foreach (var delta in deltas)
            {
                if (request.MaxTokens > 0 && sent >= request.MaxTokens)
                {
                    reason = FinishReason.Length;
                    break;
                }

                await responseStream.WriteAsync(delta, ct);
                sent++;
                if (tokenDelay > 0)
                {
                    await Task.Delay(tokenDelay, ct);
                }
            }

            var usage = new Usage { PromptTokens = (uint)CountWords(request.Messages), CompletionTokens = (uint)sent };
            await responseStream.WriteAsync(new GenerateChunk { Finish = new Finish { Reason = reason, Usage = usage } }, ct);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            // The caller is gone: stop working, and make it observable through Health.
            state.SetReady($"generations-cancelled={Interlocked.Increment(ref _cancelled)}");
        }
    }

    public override Task<CountTokensReply> CountTokens(CountTokensRequest request, ServerCallContext context) =>
        Task.FromResult(new CountTokensReply { Tokens = (uint)CountWords(request.Messages) });

    public override Task<ListModelsReply> ListModels(ListModelsRequest request, ServerCallContext context)
    {
        var reply = new ListModelsReply();
        reply.Models.Add(new ModelInfo { Id = ModelId, ContextLength = 4096, Vision = false, Tools = true, Reasoning = true });
        return Task.FromResult(reply);
    }

    private static string Reply(GenerateRequest request, string text)
    {
        if (text.Contains("[fake:request]", StringComparison.Ordinal))
        {
            return JsonSerializer.Serialize(new
            {
                temperature = request.Sampling is { HasTemperature: true } sampling ? (float?)sampling.Temperature : null,
                stop = request.Stop,
                reasoning = request.ReasoningEffort,
                images = request.Messages.SelectMany(m => m.Content).Where(c => c.PartCase == ContentPart.PartOneofCase.Image).Select(c => new { c.Image.MimeType, c.Image.Data.Length }),
                system = string.Concat(request.Messages.Where(m => m.Role == Role.System).SelectMany(m => m.Content).Select(c => c.Text)),
            });
        }

        return DirectiveReply().Match(text) is { Success: true } match ? match.Groups[1].Value : $"echo: {text}";
    }

    [GeneratedRegex("<reply>(.*?)</reply>", RegexOptions.Singleline)]
    private static partial Regex DirectiveReply();

    private static string LastUserText(IEnumerable<ChatMessage> messages) =>
        string.Concat(messages.LastOrDefault(m => m.Role == Role.User)?.Content.Where(c => c.PartCase == ContentPart.PartOneofCase.Text).Select(c => c.Text) ?? []);

    private static int CountWords(IEnumerable<ChatMessage> messages) =>
        messages.SelectMany(m => m.Content).Where(c => c.PartCase == ContentPart.PartOneofCase.Text)
            .Sum(c => c.Text.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries).Length);
}

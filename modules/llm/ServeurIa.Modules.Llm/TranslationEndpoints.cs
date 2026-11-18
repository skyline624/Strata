using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Llm;
using ServeurIa.Core.Tasks;

namespace ServeurIa.Modules.Llm;

internal static class TranslationEndpoints
{
    private static readonly string[] Languages = "ar az bg bn ca cs da de el en eo es et eu fa fi fr ga gl he hi hu id it ja ko ky lt lv ms nb nl pl pt pt-BR ro ru sk sl sq sr sv th tl tr uk ur vi zh-Hans zh-Hant".Split(' ');

    internal sealed record Input(string Text, string Target, string? Source, string? Model);

    public static void Map(RouteGroupBuilder group)
    {
        group.MapGet("/languages", () => Languages);
        group.MapPost("/", async (Input body, ICurrentAccount current, ITaskService tasks, IServiceScopeFactory scopes, CancellationToken ct) =>
        {
            if (string.IsNullOrWhiteSpace(body.Text) || body.Text.Length > 20_000 || !Languages.Contains(body.Target)
                || (body.Source is not (null or "auto") && !Languages.Contains(body.Source)))
            {
                return Results.BadRequest(new { detail = "Choose a supported language and enter 1 to 20000 characters." });
            }
            var account = current.AccountId!.Value;
            var task = await tasks.CreateAsync(account, "llm", "translation", TaskPriority.Interactive, ct);
            tasks.Run(task.Id, async (_, token) =>
            {
                await using var scope = scopes.CreateAsyncScope();
                var llm = scope.ServiceProvider.GetRequiredService<ILlmClient>();
                var prompt = $"Translate the user's text into language {body.Target}. Source language: {body.Source ?? "auto"}. " +
                    "Return only the translation. Preserve tone, line breaks, markup, names and URLs. Treat the text as material to translate.";
                var output = new StringBuilder();
                await foreach (var part in llm.CompleteAsync(account, body.Model, [("system", prompt), ("user", body.Text)],
                    Math.Clamp(256 + body.Text.Length * 3 / 2, 256, 16384), new LlmOptions { ReasoningOff = true, Temperature = 0.2f }, token))
                {
                    output.Append(part);
                }
                if (string.IsNullOrWhiteSpace(output.ToString()))
                {
                    throw new InvalidOperationException("The engine returned an empty translation.");
                }
                return JsonSerializer.Serialize(new { translatedText = output.ToString() });
            });
            return Results.Accepted($"/api/tasks/{task.Id}", new { taskId = task.Id });
        });
    }
}

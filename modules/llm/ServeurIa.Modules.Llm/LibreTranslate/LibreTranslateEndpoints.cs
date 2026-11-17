using System.Text.Json;
using System.Text.Json.Nodes;
using ServeurIa.Core.Llm;
using ServeurIa.Modules.Llm.Engine;
using ServeurIa.Modules.Llm.Http;

namespace ServeurIa.Modules.Llm.LibreTranslate;

/// <summary>
/// The LibreTranslate API for SillyTavern's Chat Translation extension: <c>POST /libretranslate/translate</c> and
/// <c>GET /libretranslate/languages</c>, plus the old gateway's <c>/v1/traductions/libre</c> aliases. A language model translates
/// (see <see cref="LibreTranslator"/>). Errors are <c>{"error":"..."}</c>. The key may travel as <c>api_key</c> (see <see cref="LibreTranslateKeyMiddleware"/>).
/// </summary>
public static class LibreTranslateEndpoints
{
    public const string Prefix = "/libretranslate";
    public const string LegacyPrefix = "/v1/traductions/libre";

    public static bool IsLibrePath(PathString path) => path.StartsWithSegments(Prefix) || path.StartsWithSegments(LegacyPrefix);

    /// <summary>The group <c>/libretranslate</c>, and the aliases in the <c>/v1</c> group.</summary>
    public static void Map(RouteGroupBuilder libre, RouteGroupBuilder v1)
    {
        // The extension posts to the address typed in its settings: accept the bare prefix too.
        libre.MapPost("/", TranslateAsync);
        libre.MapPost("/translate", TranslateAsync);
        libre.MapGet("/languages", Languages);
        v1.MapPost("/traductions/libre", TranslateAsync);
        v1.MapGet("/traductions/libre/languages", Languages);
    }

    private static IResult Languages()
    {
        var codes = LibreLanguages.Names.Keys.ToArray();
        return Results.Json(LibreLanguages.Names.Select(l => new { code = l.Key, name = l.Value, targets = codes }));
    }

    private static Task TranslateAsync(HttpContext context, ILlmClient llm, ModelRouter router) =>
        ApiPipeline.RunAsync(context, Provider.LibreTranslate, async ct =>
        {
            var (texts, isArray, source, target, format) = await ReadAsync(context.Request, ct);
            if (texts.Count == 0 || (!isArray && texts[0].Trim().Length == 0))
            {
                throw LlmApiException.BadRequest("Invalid request: missing q parameter");
            }

            if (texts.Sum(t => t.Length) is var size and > LibreTranslator.MaxChars)
            {
                throw LlmApiException.BadRequest($"Invalid request: request ({size}) exceeds text limit ({LibreTranslator.MaxChars})");
            }

            if (string.IsNullOrWhiteSpace(target))
            {
                throw LlmApiException.BadRequest("Invalid request: missing target parameter");
            }

            var to = LibreLanguages.Resolve(target) ?? throw LlmApiException.BadRequest($"{target} is not supported");
            var from = string.IsNullOrWhiteSpace(source) || source.Trim().Equals("auto", StringComparison.OrdinalIgnoreCase)
                ? "auto"
                : LibreLanguages.Resolve(source) ?? throw LlmApiException.BadRequest($"{source} is not supported");
            var html = format switch
            {
                null or "" or "text" => false,
                "html" => true,
                _ => throw LlmApiException.BadRequest($"{format} format is not supported"),
            };

            var model = await router.TranslationModelAsync(ct);
            var translated = new List<string>();
            foreach (var text in texts)
            {
                translated.Add(text.Trim().Length == 0 ? text : await LibreTranslator.TranslateAsync(llm, model, text, from, to, html, ct));
            }

            await context.Response.WriteAsJsonAsync(
                new JsonObject { ["translatedText"] = isArray ? new JsonArray([.. translated.Select(t => (JsonNode)t)]) : translated[0] },
                ct);
        });

    /// <summary>JSON, or a form (urlencoded or multipart) as LibreTranslate also accepts. <c>q</c> is a string or, in JSON, an array of strings.</summary>
    private static async Task<(List<string> Texts, bool IsArray, string? Source, string? Target, string? Format)> ReadAsync(HttpRequest request, CancellationToken ct)
    {
        if (request.HasFormContentType)
        {
            var form = await request.ReadFormAsync(ct);
            return ([.. form["q"].Select(q => q ?? "")], form["q"].Count > 1, form["source"], form["target"], form["format"]);
        }

        try
        {
            using var document = await JsonDocument.ParseAsync(request.Body, cancellationToken: ct);
            var root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                throw LlmApiException.BadRequest("Invalid request: a JSON object is expected");
            }

            var q = root.TryGetProperty("q", out var value) ? value : default;
            var texts = q.ValueKind switch
            {
                JsonValueKind.String => [q.GetString()!],
                JsonValueKind.Array when q.EnumerateArray().All(x => x.ValueKind == JsonValueKind.String) => q.EnumerateArray().Select(x => x.GetString()!).ToList(),
                _ => [],
            };
            return (texts, q.ValueKind == JsonValueKind.Array, Text(root, "source"), Text(root, "target"), Text(root, "format"));
        }
        catch (JsonException e)
        {
            throw LlmApiException.BadRequest($"Invalid request: {e.Message}");
        }
    }

    private static string? Text(JsonElement root, string name) =>
        root.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;
}

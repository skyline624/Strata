using ServeurIa.Modules.Llm.Anthropic;
using ServeurIa.Modules.Llm.Engine;
using ServeurIa.Modules.Llm.OpenAi;

namespace ServeurIa.Modules.Llm.Http;

/// <summary><c>GET /v1/models</c>, shared by both SDK families: an <c>anthropic-version</c> header selects Anthropic's shape.</summary>
public static class ModelEndpoints
{
    public static void Map(RouteGroupBuilder v1)
    {
        v1.MapGet("/models", (HttpContext context, ModelRouter router) =>
            ApiPipeline.RunAsync(context, ProviderOf(context), async ct =>
            {
                var models = await router.ListAsync(ct);
                await context.Response.WriteAsJsonAsync(
                    ProviderOf(context) == Provider.Anthropic ? AnthropicResponses.ModelList(models) : OpenAiResponses.ModelList(models),
                    ct);
            }));

        // Model ids may contain slashes (org/name).
        v1.MapGet("/models/{**id}", (string id, HttpContext context, ModelRouter router) =>
            ApiPipeline.RunAsync(context, ProviderOf(context), async ct =>
            {
                var model = (await router.ListAsync(ct)).FirstOrDefault(m => m.Id == id) ?? throw LlmApiException.ModelNotFound(id);
                await context.Response.WriteAsJsonAsync(
                    ProviderOf(context) == Provider.Anthropic ? AnthropicResponses.Model(model) : OpenAiResponses.Model(model),
                    ct);
            }));
    }

    private static Provider ProviderOf(HttpContext context) =>
        context.Request.Headers.ContainsKey("anthropic-version") ? Provider.Anthropic : Provider.OpenAi;
}

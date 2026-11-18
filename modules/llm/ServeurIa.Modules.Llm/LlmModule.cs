using Microsoft.AspNetCore.Authorization;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Access;
using ServeurIa.Core.Llm;
using ServeurIa.Core.Modules;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Infrastructure.Web;
using ServeurIa.Modules.Llm.Anthropic;
using ServeurIa.Modules.Llm.Conversations;
using ServeurIa.Modules.Llm.Engine;
using ServeurIa.Modules.Llm.Http;
using ServeurIa.Modules.Llm.LibreTranslate;
using ServeurIa.Modules.Llm.OpenAi;
using ServeurIa.Modules.Llm.Responses;

namespace ServeurIa.Modules.Llm;

/// <summary>
/// Language models: the OpenAI (chat, completions, Responses) and Anthropic compatible API (<c>/v1</c>), the LibreTranslate compatible
/// translation (<c>/libretranslate</c>), and the conversations of the console chat (<c>/api/llm/conversations</c>).
/// Requests reach engines only through the scheduler.
/// </summary>
public sealed class LlmModule : IBrainModule
{
    public string Id => ModelRouter.Module;

    public void AddServices(IServiceCollection services, IConfiguration configuration)
    {
        services.AddSingleton<IModelContributor, LlmModelContributor>();
        services.AddSingleton<IAuthorizationMiddlewareResultHandler, ProviderAuthResultHandler>();
        services.AddSafeFetcher();
        services.AddSingleton<ModelRouter>();
        services.AddSingleton<LlmGateway>();
        services.AddScoped<ILlmClient, LlmClient>();
        services.AddSingleton<ImageLoader>();
        services.AddSingleton<OpenAiTranslator>();
        services.AddSingleton<AnthropicTranslator>();
        services.AddSingleton<ResponsesTranslator>();
        services.AddSingleton<ResponseRegistry>();
        services.AddSingleton<IStartupFilter, LibreTranslateKeyStartupFilter>();
    }

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
        // Console users pass, keys need the scope.
        var policy = Scopes.Policy(Scopes.Llm);

        var v1 = endpoints.MapGroup("/v1").WithTags("LLM").RequireAuthorization(policy);
        OpenAiEndpoints.Map(v1);
        AnthropicEndpoints.Map(v1);
        ModelEndpoints.Map(v1);
        ResponsesEndpoints.Map(v1);

        // SillyTavern sends its key as api_key in the body: LibreTranslateKeyMiddleware turns it into a Bearer header before authentication.
        LibreTranslateEndpoints.Map(endpoints.MapGroup(LibreTranslateEndpoints.Prefix).WithTags("LLM").RequireAuthorization(policy), v1);

        ConversationEndpoints.Map(endpoints.MapGroup("/api/llm/conversations").WithTags("LLM").RequireAuthorization(policy));
        TranslationEndpoints.Map(endpoints.MapGroup("/api/llm/translations").WithTags("LLM").RequireAuthorization(policy));
        LlmSettingsEndpoints.Map(endpoints.MapGroup("/api/llm/settings").WithTags("LLM").RequireAuthorization(Scopes.Policy(Scopes.Admin)));
    }
}

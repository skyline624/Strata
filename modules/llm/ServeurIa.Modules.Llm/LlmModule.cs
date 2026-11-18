using Microsoft.AspNetCore.Authorization;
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
using ServeurIa.Modules.Llm.OpenAi;

namespace ServeurIa.Modules.Llm;

/// <summary>
/// Language models: the OpenAI and Anthropic compatible API (<c>/v1</c>), and the conversations of the console chat
/// (<c>/api/llm/conversations</c>). Requests reach engines only through the scheduler.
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
    }

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
        // Console users pass, keys need the scope.
        var policy = Scopes.Policy(Scopes.Llm);

        var v1 = endpoints.MapGroup("/v1").WithTags("LLM").RequireAuthorization(policy);
        OpenAiEndpoints.Map(v1);
        AnthropicEndpoints.Map(v1);
        ModelEndpoints.Map(v1);

        ConversationEndpoints.Map(endpoints.MapGroup("/api/llm/conversations").WithTags("LLM").RequireAuthorization(policy));
        TranslationEndpoints.Map(endpoints.MapGroup("/api/llm/translations").WithTags("LLM").RequireAuthorization(policy));
    }
}

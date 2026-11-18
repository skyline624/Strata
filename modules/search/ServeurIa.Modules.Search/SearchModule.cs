using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Access;
using ServeurIa.Core.Modules;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Infrastructure.Web;
using ServeurIa.Modules.Search.Agent;
using ServeurIa.Modules.Search.Browser;
using ServeurIa.Modules.Search.Pages;
using ServeurIa.Modules.Search.Providers;

namespace ServeurIa.Modules.Search;

/// <summary>
/// Search: web search (SearXNG, a compose companion), reading pages (public addresses only, JavaScript pages through a Playwright
/// companion behind a filtering proxy), and a research agent that answers a question from what it read, with checked citations.
/// A native module of the brain: no gRPC engine, no card. See docs/modules/search.md.
/// </summary>
public sealed class SearchModule : IBrainModule
{
    public const string ModuleId = "search";

    public string Id => ModuleId;

    public void AddServices(IServiceCollection services, IConfiguration configuration)
    {
        services.Configure<SearchOptions>(configuration.GetSection("Search"));
        if (configuration.GetValue<bool>("Search:NativeWorkers"))
        {
            Infrastructure.Hosting.ModuleWorker.Register(services, "searxng", 18080);
            Infrastructure.Hosting.ModuleWorker.Register(services, "playwright", 13000, configuration.GetValue("Search:BrowserProxyPort", 3128));
        }
        services.AddSafeFetcher();
        services.AddSingleton<IModelContributor, SearchModelContributor>();
        services.AddHttpClient(SearxngProvider.HttpClientName, client => client.Timeout = TimeSpan.FromSeconds(20));
        services.AddSingleton<ISearchProvider, SearxngProvider>();
        services.AddSingleton<SearchSettingsService>();
        services.AddSingleton<IPageRenderer, PlaywrightRenderer>();
        services.AddSingleton<PageService>();
        services.AddSingleton<SearchService>();
        services.AddSingleton<ResearchService>();
        services.AddScoped<ResearchAgent>();
        services.AddHostedService<BrowserProxyService>();
        services.AddHostedService<InterruptedResearches>();
        services.AddSingleton<ResearchRetention>();
        services.AddHostedService(sp => sp.GetRequiredService<ResearchRetention>());
    }

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
        var search = endpoints.MapGroup("/api/search")
            .WithTags("Search")
            .RequireAuthorization(Scopes.Policy(Scopes.Search))
            .WithSearchErrors();
        search.MapSearchEndpoints();
    }
}

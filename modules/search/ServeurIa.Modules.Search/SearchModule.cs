using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Access;
using ServeurIa.Core.Modules;
using ServeurIa.Core.Web;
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
            if (configuration.GetValue<bool>("Search:YacyEnabled"))
            {
                Infrastructure.Hosting.ModuleWorker.Register(services, "yacy", 18090);
            }

            Infrastructure.Hosting.ModuleWorker.Register(services, "searxng", 18080);
            Infrastructure.Hosting.ModuleWorker.Register(services, "playwright", 13000, configuration.GetValue("Search:BrowserProxyPort", 3128));
        }
        services.AddSafeFetcher();
        // The mandatory blocklist of .onion addresses (Ahmia's hashlist) is a hosted service: the first load happens
        // before any request is served, so the filter is verified from the first .onion fetch or result.
        services.AddSingleton<OnionBlocklist>();
        services.AddHostedService(sp => sp.GetRequiredService<OnionBlocklist>());
        // .onion URLs cannot be resolved by the system: when a Tor proxy is configured, fetcher goes through it for them.
        services.AddSingleton<IWebFetcher>(sp =>
        {
            var inner = sp.GetRequiredService<SafeFetcher>();
            var options = sp.GetRequiredService<IOptions<SearchOptions>>().Value;
            return options.TorProxy is not { } proxy
                ? inner
                : new OnionAwareFetcher(inner, proxy, sp.GetRequiredService<SafeFetcherOptions>(), sp.GetRequiredService<OnionBlocklist>());
        });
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

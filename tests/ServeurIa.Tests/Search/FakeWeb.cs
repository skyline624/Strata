using System.Collections.Concurrent;
using System.Net;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using ServeurIa.Infrastructure.Web;

namespace ServeurIa.Tests.Search;

/// <summary>
/// A web server on loopback that the tests script: fake pages, a fake SearXNG, redirects, slow or endless bodies. The production
/// <see cref="IpPolicy"/> blocks loopback, so tests that read from it use <see cref="Open"/>, an injected policy for tests only.
/// </summary>
internal sealed class FakeWeb : IAsyncDisposable
{
    private readonly WebApplication _app;
    private readonly ConcurrentDictionary<string, Func<HttpContext, Task>> _routes = new();

    public ConcurrentQueue<string> Requests { get; } = new();

    /// <summary>The headers of each request, by lower-case name (a request object cannot be read after it ended).</summary>
    public ConcurrentQueue<Dictionary<string, string>> Seen { get; } = new();

    private FakeWeb(WebApplication app, int port)
    {
        _app = app;
        Port = port;
    }

    public int Port { get; }

    public string Base => $"http://127.0.0.1:{Port}";

    /// <summary>The policy of a test that reads from this server: loopback IPv4 only. Nothing else is let through.</summary>
    public static IpPolicy Open { get; } = IpPolicy.ForTests(ip => ip.Equals(IPAddress.Loopback));

    /// <summary>Options for a fetcher that may name any port (the server's is random) and has no pause between requests.</summary>
    public static SafeFetcherOptions Options() => new() { AllowedPorts = null, HostMinInterval = TimeSpan.Zero };

    public static async Task<FakeWeb> StartAsync()
    {
        var builder = WebApplication.CreateSlimBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Logging.ClearProviders();
        var app = builder.Build();
        FakeWeb? web = null;
        app.Run(async context =>
        {
            web!.Requests.Enqueue(context.Request.Path + context.Request.QueryString);
            web.Seen.Enqueue(context.Request.Headers.ToDictionary(h => h.Key.ToLowerInvariant(), h => h.Value.ToString()));
            if (web._routes.TryGetValue(context.Request.Path, out var handler))
            {
                await handler(context);
            }
            else
            {
                context.Response.StatusCode = 404;
            }
        });
        await app.StartAsync();
        var port = new Uri(app.Urls.First()).Port;
        web = new FakeWeb(app, port);
        return web;
    }

    public FakeWeb Route(string path, Func<HttpContext, Task> handler)
    {
        _routes[path] = handler;
        return this;
    }

    public FakeWeb Html(string path, string html) => Route(path, c =>
    {
        c.Response.ContentType = "text/html; charset=utf-8";
        return c.Response.WriteAsync(html);
    });

    public FakeWeb Text(string path, string text, string type = "text/plain") => Route(path, c =>
    {
        c.Response.ContentType = type;
        return c.Response.WriteAsync(text);
    });

    public FakeWeb Redirect(string path, string location, int status = 302) => Route(path, c =>
    {
        c.Response.StatusCode = status;
        c.Response.Headers.Location = location;
        return Task.CompletedTask;
    });

    public int Hits(string path) => Requests.Count(r => r == path || r.StartsWith(path + "?", StringComparison.Ordinal));

    public async ValueTask DisposeAsync()
    {
        await _app.StopAsync();
        await _app.DisposeAsync();
    }
}

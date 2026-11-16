using Microsoft.AspNetCore.HttpOverrides;
using Microsoft.Extensions.FileProviders;
using ServeurIa.Core.Configuration;

namespace ServeurIa.Brain.Hosting;

/// <summary>Listening ports and certificate, and the compiled console served by the brain.</summary>
public static class HostingExtensions
{
    private static readonly string[] ApiPrefixes = ["/api", "/v1", "/mcp", "/openapi", "/health"];

    /// <summary>
    /// With <c>HttpsPort</c> set, Kestrel listens on <c>HttpPort</c> (default 8080) and on <c>HttpsPort</c> with the
    /// certificate of <see cref="TlsCertificates"/>. Without it, the usual ASP.NET Core URL settings apply.
    /// </summary>
    public static WebApplicationBuilder ConfigureListeners(this WebApplicationBuilder builder)
    {
        var config = builder.Configuration;
        var httpsPort = config.GetValue<int>("HttpsPort");
        if (httpsPort <= 0)
        {
            return builder;
        }

        var httpPort = config.GetValue<int?>("HttpPort") ?? 8080;
        var hosts = (config["TlsHosts"] ?? "").Split([',', ';', ' '], StringSplitOptions.RemoveEmptyEntries);
        var certificate = TlsCertificates.Load(config["TlsCertFile"], config["TlsKeyFile"], Path.GetFullPath(config["DataDir"] ?? "./data"), hosts);
        builder.WebHost.ConfigureKestrel(kestrel =>
        {
            kestrel.ListenAnyIP(httpPort);
            kestrel.ListenAnyIP(httpsPort, listen => listen.UseHttps(certificate));
        });
        return builder;
    }

    /// <summary>Trusts <c>X-Forwarded-For/Proto</c> from a reverse proxy when <c>ForwardedHeaders</c> is true.</summary>
    public static WebApplication UseForwardedHeadersWhenConfigured(this WebApplication app)
    {
        if (app.Configuration.GetValue<bool>("ForwardedHeaders"))
        {
            var options = new ForwardedHeadersOptions { ForwardedHeaders = ForwardedHeaders.XForwardedFor | ForwardedHeaders.XForwardedProto };
            options.KnownIPNetworks.Clear();
            options.KnownProxies.Clear();
            app.UseForwardedHeaders(options);
        }

        return app;
    }

    /// <summary>Serves the console files and returns the folder, or null when there is no console to serve.</summary>
    public static IFileProvider? UseConsoleFiles(this WebApplication app)
    {
        var root = app.Services.GetRequiredService<Microsoft.Extensions.Options.IOptions<BrainOptions>>().Value.WebRoot;
        if (root is null || !File.Exists(Path.Combine(root, "index.html")))
        {
            return null;
        }

        var files = new PhysicalFileProvider(root);
        app.UseStaticFiles(new StaticFileOptions
        {
            FileProvider = files,
            OnPrepareResponse = ctx =>
            {
                // Vite names built files by content, so they never change.
                if (ctx.Context.Request.Path.StartsWithSegments("/assets"))
                {
                    ctx.Context.Response.Headers.CacheControl = "public,max-age=31536000,immutable";
                }
            },
        });
        return files;
    }

    /// <summary>
    /// Any other GET that matches no endpoint gets <c>index.html</c>, so the console's client-side routes survive a
    /// reload. The API prefixes keep their 404.
    /// </summary>
    public static IEndpointRouteBuilder MapConsoleFallback(this IEndpointRouteBuilder endpoints, IFileProvider files)
    {
        var index = files.GetFileInfo("index.html");
        endpoints.MapFallback(context =>
        {
            var path = context.Request.Path;
            if (!HttpMethods.IsGet(context.Request.Method) || ApiPrefixes.Any(p => path.StartsWithSegments(p)) || Path.HasExtension(path.Value))
            {
                context.Response.StatusCode = StatusCodes.Status404NotFound;
                return Task.CompletedTask;
            }

            context.Response.Headers.CacheControl = "no-cache";
            context.Response.ContentType = "text/html; charset=utf-8";
            return context.Response.SendFileAsync(index);
        });
        return endpoints;
    }
}

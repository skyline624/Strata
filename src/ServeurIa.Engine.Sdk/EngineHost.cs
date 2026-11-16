using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Server.Kestrel.Core;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Console;

namespace ServeurIa.Engine.Sdk;

/// <summary>Hosts an engine: gRPC over a Unix socket (HTTP/2 only), the <c>Engine</c> service, JSON logs on stdout.</summary>
public static class EngineHost
{
    /// <summary>
    /// Runs the engine until it is shut down. <paramref name="configure"/> adds services,
    /// <paramref name="map"/> maps the engine's own gRPC services (<c>Llm</c>, <c>Audio</c>) and may fetch
    /// <see cref="EngineStateTracker"/> from <c>app.Services</c> to flip the state to READY.
    /// </summary>
    /// <returns>Process exit code: 0 on clean stop, 2 on bad arguments.</returns>
    public static async Task<int> RunAsync(
        string[] args,
        EngineOptions options,
        Action<WebApplicationBuilder>? configure = null,
        Action<WebApplication>? map = null)
    {
        EngineLaunch launch;
        try
        {
            launch = EngineLaunch.Parse(args, Environment.GetEnvironmentVariable("SERVEURIA_ENGINE_ID") ?? options.Module);
        }
        catch (ArgumentException e)
        {
            await Console.Error.WriteLineAsync(e.Message);
            return 2;
        }

        if (Path.GetDirectoryName(Path.GetFullPath(launch.Socket)) is { Length: > 0 } dir)
        {
            Directory.CreateDirectory(dir);
        }

        File.Delete(launch.Socket); // stale socket from a previous run

        var builder = WebApplication.CreateSlimBuilder();
        builder.Logging.ClearProviders();
        builder.Logging.AddConsoleFormatter<JsonLineFormatter, ConsoleFormatterOptions>();
        builder.Logging.AddConsole(o => o.FormatterName = JsonLineFormatter.FormatterName);
        builder.Logging.AddFilter("Microsoft", LogLevel.Warning);
        builder.WebHost.ConfigureKestrel(k => k.ListenUnixSocket(launch.Socket, l => l.Protocols = HttpProtocols.Http2));
        builder.Services.AddSingleton(launch).AddSingleton(options).AddSingleton<EngineStateTracker>();
        builder.Services.AddGrpc(o => o.MaxReceiveMessageSize = 256 * 1024 * 1024);
        configure?.Invoke(builder);

        var app = builder.Build();
        app.MapGrpcService<EngineService>();
        map?.Invoke(app);

        app.Logger.LogInformation("engine {Engine} ({Module}) listening on {Socket}", launch.EngineId, options.Module, launch.Socket);
        await app.RunAsync();
        return 0;
    }
}

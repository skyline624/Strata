using Grpc.Core;
using ModelContextProtocol;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Media;
using ServeurIa.Core.Scheduling;
using ServeurIa.Modules.Audio;
using ServeurIa.Modules.Image;
using ServeurIa.Modules.Llm.Http;
using ServeurIa.Modules.Model3d;
using ServeurIa.Modules.Music;
using ServeurIa.Modules.Osint;
using ServeurIa.Modules.Search;
using ServeurIa.Modules.Video;

namespace ServeurIa.Brain.Mcp;

/// <summary>Turns the failures the services raise (the ones the HTTP API maps to a status) into an MCP tool error that says why.</summary>
internal static class ToolErrors
{
    public static async Task<T> GuardAsync<T>(Func<Task<T>> action)
    {
        try
        {
            return await action();
        }
        catch (Exception e) when (Describe(e) is { } message)
        {
            throw new McpException(message, e);
        }
    }

    private static string? Describe(Exception e) => e switch
    {
        McpException or OperationCanceledException => null,
        AudioException audio => audio.Message,
        VideoException video => video.Message,
        ImageException image => image.Message,
        MusicException music => music.Message,
        Model3dException model3d => model3d.Message,
        SearchException or ServeurIa.Modules.Search.Providers.SearchProviderException or ServeurIa.Core.Web.WebFetchException => SearchErrors.Describe(e)!.Value.Message,
        OsintException osint => osint.Message,
        MediaException media => media.Message,
        LlmApiException or SchedulerRejectedException or EngineStartException or RpcException => LlmApiException.From(e).Message,
        // Profile service contract: invalid input, unknown profile, conflict.
        ArgumentException or KeyNotFoundException or InvalidOperationException => e.Message,
        _ => null,
    };
}

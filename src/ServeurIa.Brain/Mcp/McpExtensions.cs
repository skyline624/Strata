using System.Text.Json;
using System.Text.Json.Serialization;
using ModelContextProtocol;
using ModelContextProtocol.AspNetCore;
using ServeurIa.Core.Access;

namespace ServeurIa.Brain.Mcp;

/// <summary>
/// The MCP server: streamable HTTP on <c>/mcp</c>, stateless (every request is independent, so the API key of the request
/// is the identity of the tool call). The endpoint needs the <c>mcp</c> scope; each tool adds the scope of its module
/// with <c>[Authorize]</c>, which hides it from callers that lack the scope and refuses their calls.
/// </summary>
public static class McpExtensions
{
    public const string Path = "/mcp";

    public static IServiceCollection AddBrainMcp(this IServiceCollection services)
    {
        services.AddMcpServer(o => o.ServerInfo = new() { Name = "serveur-ia", Version = "0.1.0" })
            .WithHttpTransport(o => o.SessionMode = HttpServerSessionMode.Stateless)
            .AddAuthorizationFilters()
            .WithTools<LlmTools>()
            .WithTools<AudioTools>()
            .WithTools<VideoTools>()
            .WithTools<ImageTools>()
            .WithTools<MusicTools>()
            .WithTools<Model3dTools>()
            // Structured output schemas can require nullable properties to be present.
            .WithTools<SearchTools>(new JsonSerializerOptions(McpJsonUtilities.DefaultOptions)
            {
                DefaultIgnoreCondition = JsonIgnoreCondition.Never,
            })
            .WithTools<OsintTools>()
            .WithTools<SystemTools>();
        return services;
    }

    public static IEndpointRouteBuilder MapBrainMcp(this IEndpointRouteBuilder app)
    {
        app.MapMcp(Path).RequireAuthorization(Scopes.Policy(Scopes.Mcp));
        return app;
    }
}

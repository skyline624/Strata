using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace ServeurIa.Core.Modules;

/// <summary>A capability of the system (LLM, Audio...) that the Brain can enable.</summary>
public interface IBrainModule
{
    string Id { get; }

    void AddServices(IServiceCollection services, IConfiguration configuration);

    void MapEndpoints(IEndpointRouteBuilder endpoints);
}

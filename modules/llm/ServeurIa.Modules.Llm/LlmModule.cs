using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Modules;

namespace ServeurIa.Modules.Llm;

public sealed class LlmModule : IBrainModule
{
    public string Id => "llm";

    public void AddServices(IServiceCollection services, IConfiguration configuration)
    {
    }

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
    }
}

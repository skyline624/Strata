using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Modules;

namespace ServeurIa.Modules.Audio;

public sealed class AudioModule : IBrainModule
{
    public string Id => "audio";

    public void AddServices(IServiceCollection services, IConfiguration configuration)
    {
    }

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
    }
}

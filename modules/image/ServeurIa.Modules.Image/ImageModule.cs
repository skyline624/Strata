using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using ServeurIa.Core.Access;
using ServeurIa.Core.Media;
using ServeurIa.Core.Modules;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Image.Domain;

namespace ServeurIa.Modules.Image;

/// <summary>
/// Image: text-to-image, references (edit, subject, style), image-to-image strength, batches and LoRAs (Qwen-Image). Files live
/// in the shared media library (<c>/api/media</c>) and LoRAs in the shared store (<c>/api/loras</c>). Generation reaches
/// engines only through the scheduler.
/// </summary>
public sealed class ImageModule : IBrainModule
{
    public string Id => ImageModels.Module;

    public void AddServices(IServiceCollection services, IConfiguration configuration)
    {
        services.AddSingleton<IModelContributor, ImageModelContributor>();
        services.AddSingleton<IMediaUsage, ImageMediaUsage>();
        services.AddSingleton<ImageModels>();
        services.AddSingleton<GenerationService>();
        services.AddSingleton<CreativeJobs>();
        services.AddHostedService<InterruptedJobs>();
    }

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
        var image = endpoints.MapGroup("/api/image")
            .WithTags("Image")
            .RequireAuthorization(Scopes.Policy(Scopes.Image))
            .WithImageErrors();
        image.MapGenerationEndpoints();
        CreativeJobs.Map(image);
        image.MapGet("/models", (ImageModels models, CancellationToken ct) => models.ListAsync(ct));
    }

    /// <summary>
    /// A library file that a generation made or took as a reference cannot be deleted from the library: its images go with their
    /// generation (<c>DELETE /api/image/generations/{id}</c>).
    /// </summary>
    internal sealed class ImageMediaUsage(IServiceScopeFactory scopes) : IMediaUsage
    {
        public async Task<bool> IsUsedAsync(Guid accountId, Guid mediaId, CancellationToken ct)
        {
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            var key = mediaId.ToString();
            return await db.Set<Generation>().OwnedBy(accountId).AnyAsync(g => g.MediaIdsJson.Contains(key) || g.ParamsJson.Contains(key), ct);
        }
    }

    /// <summary>Tasks left running by a restart are failed by the core; their generations must not stay "Running".</summary>
    private sealed class InterruptedJobs(IServiceScopeFactory scopes, TimeProvider time) : IHostedService
    {
        public async Task StartAsync(CancellationToken cancellationToken)
        {
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            var now = time.GetUtcNow();
            await db.Set<Generation>().IgnoreQueryFilters()
                .Where(g => g.State == JobState.Queued || g.State == JobState.Running)
                .ExecuteUpdateAsync(s => s.SetProperty(x => x.State, JobState.Failed).SetProperty(x => x.Error, "interrupted by restart").SetProperty(x => x.EndedAt, now), cancellationToken);
        }

        public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;
    }
}

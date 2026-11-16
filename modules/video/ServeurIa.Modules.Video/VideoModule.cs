using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using ServeurIa.Core.Access;
using ServeurIa.Core.Media;
using ServeurIa.Core.Modules;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Video.Domain;

namespace ServeurIa.Modules.Video;

/// <summary>
/// Video: sequences (MiniMax H3, LTX), LoRAs, montages and the ref2va prompt helper. Files live in the shared media library
/// (<c>/api/media</c>). Generation reaches engines only through the scheduler; montages are ffmpeg on the CPU.
/// </summary>
public sealed class VideoModule : IBrainModule
{
    public string Id => VideoModels.Module;

    public void AddServices(IServiceCollection services, IConfiguration configuration)
    {
        // LoRA uploads can be large.
        services.Configure<FormOptions>(o => o.MultipartBodyLengthLimit = Math.Max(o.MultipartBodyLengthLimit, IMediaStore.MaxUploadBytes));
        services.AddSingleton<IModelContributor, VideoModelContributor>();
        services.AddSingleton<IMediaUsage, VideoMediaUsage>();
        services.AddSingleton<VideoModels>();
        services.AddSingleton<SequenceService>();
        services.AddSingleton<MontageService>();
        services.AddHostedService<InterruptedJobs>();
    }

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
        var video = endpoints.MapGroup("/api/video")
            .WithTags("Video")
            .RequireAuthorization(Scopes.Policy(Scopes.Video))
            .WithVideoErrors();
        video.MapSequenceEndpoints();
        video.MapLoraEndpoints();

        video.MapGet("/models", (VideoModels models, CancellationToken ct) => models.ListAsync(ct));
        video.MapPost("/prompt/ref2va", (Ref2VaRequest request) => Ref2Va.Compose(request));
    }

    /// <summary>A library file used by a sequence (its video or an input) or by a montage cannot be deleted.</summary>
    private sealed class VideoMediaUsage(IServiceScopeFactory scopes) : IMediaUsage
    {
        public async Task<bool> IsUsedAsync(Guid accountId, Guid mediaId, CancellationToken ct)
        {
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            var key = mediaId.ToString();
            return await db.Set<Sequence>().OwnedBy(accountId).AnyAsync(s => s.MediaId == mediaId || s.ParamsJson.Contains(key), ct)
                || await db.Set<Montage>().OwnedBy(accountId).AnyAsync(m => m.MediaId == mediaId || m.MusicMediaId == mediaId || m.ItemsJson.Contains(key), ct);
        }
    }

    /// <summary>Tasks left running by a restart are failed by the core; their sequences and montages must not stay "Running".</summary>
    private sealed class InterruptedJobs(IServiceScopeFactory scopes) : IHostedService
    {
        public async Task StartAsync(CancellationToken cancellationToken)
        {
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            await db.Set<Sequence>().IgnoreQueryFilters()
                .Where(s => s.State == JobState.Queued || s.State == JobState.Running)
                .ExecuteUpdateAsync(s => s.SetProperty(x => x.State, JobState.Failed).SetProperty(x => x.Error, "interrupted by restart"), cancellationToken);
            await db.Set<Montage>().IgnoreQueryFilters()
                .Where(m => m.State == JobState.Queued || m.State == JobState.Running)
                .ExecuteUpdateAsync(s => s.SetProperty(x => x.State, JobState.Failed).SetProperty(x => x.Error, "interrupted by restart"), cancellationToken);
        }

        public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;
    }
}

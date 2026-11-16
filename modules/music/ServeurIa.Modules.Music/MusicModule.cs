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
using ServeurIa.Modules.Music.Domain;

namespace ServeurIa.Modules.Music;

/// <summary>
/// Music: for now the playlists (rebuild the playlist of a YouTube video: import tracks and takes, retain one take per track,
/// assemble with chapters, then the YouTube video, the thumbnail and the texts drafted by the local model). Song generation and
/// listening will join it. Files live in the shared media library (<c>/api/media</c>); everything here is CPU work or the LLM.
/// </summary>
public sealed class MusicModule : IBrainModule
{
    public const string ModuleId = "music";

    public string Id => ModuleId;

    public void AddServices(IServiceCollection services, IConfiguration configuration)
    {
        services.AddSingleton<IModelContributor, MusicModelContributor>();
        services.AddSingleton<IMediaUsage, MusicMediaUsage>();
        services.AddSingleton<PlaylistJobs>();
        services.AddSingleton<PlaylistService>();
        services.AddSingleton<ImportService>();
        services.AddSingleton<AssemblyService>();
        services.AddSingleton<VideoService>();
        services.AddSingleton<ThumbnailService>();
        services.AddSingleton<DraftingService>();
        services.AddHostedService<InterruptedJobs>();
    }

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
        var music = endpoints.MapGroup("/api/music")
            .WithTags("Music")
            .RequireAuthorization(Scopes.Policy(Scopes.Music))
            .WithMusicErrors();
        music.MapPlaylistEndpoints();
    }

    /// <summary>A library file that a playlist holds (a take, the assembled audio, the background, the video, the thumbnail) cannot be deleted.</summary>
    internal sealed class MusicMediaUsage(IServiceScopeFactory scopes) : IMediaUsage
    {
        public async Task<bool> IsUsedAsync(Guid accountId, Guid mediaId, CancellationToken ct)
        {
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            var key = mediaId.ToString();
            return await db.Set<Playlist>().OwnedBy(accountId).AnyAsync(p => p.AssemblyMediaId == mediaId || p.BackgroundMediaId == mediaId || p.VideoMediaId == mediaId || p.ThumbnailMediaId == mediaId, ct)
                || await db.Set<PlaylistTrack>().OwnedBy(accountId).AnyAsync(t => t.TakesJson.Contains(key), ct);
        }
    }

    /// <summary>Tasks left running by a restart are failed by the core; their playlist jobs must not stay "Running".</summary>
    private sealed class InterruptedJobs(IServiceScopeFactory scopes, TimeProvider time) : IHostedService
    {
        public async Task StartAsync(CancellationToken cancellationToken)
        {
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            var now = time.GetUtcNow();
            const string reason = "interrupted by restart";
            var playlists = db.Set<Playlist>().IgnoreQueryFilters();
            await playlists.Where(p => p.AssemblyState == JobState.Queued || p.AssemblyState == JobState.Running)
                .ExecuteUpdateAsync(s => s.SetProperty(p => p.AssemblyState, JobState.Failed).SetProperty(p => p.AssemblyError, reason).SetProperty(p => p.UpdatedAt, now), cancellationToken);
            await playlists.Where(p => p.VideoState == JobState.Queued || p.VideoState == JobState.Running)
                .ExecuteUpdateAsync(s => s.SetProperty(p => p.VideoState, JobState.Failed).SetProperty(p => p.VideoError, reason).SetProperty(p => p.UpdatedAt, now), cancellationToken);
            await playlists.Where(p => p.DraftState == JobState.Queued || p.DraftState == JobState.Running)
                .ExecuteUpdateAsync(s => s.SetProperty(p => p.DraftState, JobState.Failed).SetProperty(p => p.DraftError, reason).SetProperty(p => p.UpdatedAt, now), cancellationToken);
        }

        public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;
    }
}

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
/// Music: the playlists (rebuild the playlist of a YouTube video: import tracks and takes, retain one take per track,
/// assemble with chapters, then the YouTube video, the thumbnail and the texts drafted by the local model: CPU work or the LLM) and
/// the songs (YuE2 on a GPU engine, through the scheduler). Listening will join it. Files live in the shared media library (<c>/api/media</c>).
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
        services.AddSingleton<IMediaUsage, SongMediaUsage>();
        services.AddSingleton<MusicModels>();
        services.AddSingleton<SongService>();
        services.AddHostedService<InterruptedJobs>();
    }

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
        var music = endpoints.MapGroup("/api/music")
            .WithTags("Music")
            .RequireAuthorization(Scopes.Policy(Scopes.Music))
            .WithMusicErrors();
        music.MapPlaylistEndpoints();
        music.MapSongEndpoints();
        music.MapPost("/listen/{id:guid}", Listening.StartAsync);
        music.MapPost("/listen/suno/compare", SunoValidation.CompareAsync);
        music.MapPost("/listen/suno/validate", SunoValidation.ValidateAsync);
    }

    /// <summary>The audio of a song cannot be deleted from the library: it goes with its song (<c>DELETE /api/music/songs/{id}</c>).</summary>
    internal sealed class SongMediaUsage(IServiceScopeFactory scopes) : IMediaUsage
    {
        public async Task<bool> IsUsedAsync(Guid accountId, Guid mediaId, CancellationToken ct)
        {
            await using var scope = scopes.CreateAsyncScope();
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            return await db.Set<Song>().OwnedBy(accountId).AnyAsync(s => s.MediaId == mediaId, ct);
        }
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
            await db.Set<Song>().IgnoreQueryFilters().Where(x => x.State == JobState.Queued || x.State == JobState.Running)
                .ExecuteUpdateAsync(s => s.SetProperty(x => x.State, JobState.Failed).SetProperty(x => x.Error, reason).SetProperty(x => x.EndedAt, now), cancellationToken);
        }

        public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;
    }
}

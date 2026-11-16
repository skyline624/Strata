using System.Text.Json;
using Grpc.Core;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Contracts.Music.V1;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using ServeurIa.Core.Scheduling;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Engines;
using ServeurIa.Infrastructure.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Music.Domain;
using Cot = ServeurIa.Contracts.Music.V1.ChainOfThought;
using MusicGrpc = ServeurIa.Contracts.Music.V1.Music;

namespace ServeurIa.Modules.Music;

/// <summary>
/// Song generation (YuE2): validates a request, records it with a Batch task, then in the background leases the engine of the model,
/// streams <c>Music.GenerateSong</c> and imports the WAV into the library. The lease is held for the call only. The stages shown on
/// the task are the engine's own: <c>abc</c>, <c>tokens</c>, <c>synthesis</c>, <c>decode</c>, then <c>import</c> and <c>done</c>.
/// </summary>
public sealed class SongService(
    IServiceScopeFactory scopes,
    ITaskService tasks,
    IScheduler scheduler,
    MusicModels models,
    IMediaStore media,
    IEnumerable<IMediaUsage> usages,
    TimeProvider time)
{
    public const int MaxLyrics = 10_000;
    public const int MaxStyle = 2_000;
    public const int MaxAbc = 12_000;
    public const int MinSteps = 4;
    public const int MaxSteps = 100;
    public const int DefaultSteps = 30;

    private static readonly string[] ChainsOfThought = ["full", "melody", "off"];

    // Where each stage sits on the 0..100 bar of the task (import 98 and done 100 are set by the run itself).
    private static readonly Dictionary<string, (double From, double To)> Ranges = new(StringComparer.OrdinalIgnoreCase)
    {
        ["abc"] = (0, 10),
        ["tokens"] = (10, 70),
        ["synthesis"] = (70, 90),
        ["decode"] = (90, 97),
    };

    private sealed record Checked(string Lyrics, string Style, string? Abc, string Cot, int Steps, double? Cfg, long? Seed);

    public Task<Song> StartAsync(Guid accountId, SongBody body, CancellationToken ct) => StartAsync(accountId, body, null, ct);

    /// <summary>A new song with the parameters of an existing one and a new seed.</summary>
    public async Task<Song> VaryAsync(Guid accountId, Guid id, VaryBody body, CancellationToken ct)
    {
        var source = await FindAsync(accountId, id, ct);
        var seed = body.Seed ?? Random.Shared.NextInt64(1, long.MaxValue);
        if (body.Seed is null && seed == source.Seed)
        {
            seed--;
        }

        var copy = new SongBody(
            source.ModelId,
            source.Lyrics,
            source.Style,
            body.KeepScore == false ? null : source.AbcScore,
            source.ChainOfThought,
            source.Steps,
            source.Cfg is { } cfg ? (float)cfg : null,
            seed);
        return await StartAsync(accountId, copy, source.Id, ct);
    }

    private async Task<Song> StartAsync(Guid accountId, SongBody body, Guid? parentId, CancellationToken ct)
    {
        if (string.IsNullOrWhiteSpace(body.Lyrics))
        {
            throw new MusicException(400, "The lyrics are required.");
        }

        var check = Validate(body.Lyrics, body.Style, body.AbcScore, body.ChainOfThought, body.Steps, body.Cfg, body.Seed);
        var route = await models.ResolveAsync(body.Model, ct);
        var request = new SongRequest
        {
            Model = route.ModelId,
            Lyrics = check.Lyrics,
            Style = check.Style,
            AbcScore = check.Abc ?? "",
            ChainOfThought = CotOf(check.Cot),
            Steps = (uint)check.Steps,
            OutputPath = media.NewScratchPath(".wav"),
        };
        if (check.Cfg is { } cfg)
        {
            request.Cfg = (float)cfg;
        }

        if (check.Seed is { } seed)
        {
            request.Seed = (ulong)seed;
        }

        var task = await tasks.CreateAsync(accountId, MusicModule.ModuleId, "song", TaskPriority.Batch, ct);
        var song = new Song
        {
            AccountId = accountId,
            EngineId = route.EngineId,
            ModelId = route.ModelId,
            Lyrics = check.Lyrics,
            Style = check.Style,
            AbcScore = check.Abc,
            ChainOfThought = check.Cot,
            Steps = check.Steps,
            Cfg = check.Cfg,
            Seed = check.Seed,
            State = JobState.Queued,
            TaskId = task.Id,
            ParentSongId = parentId,
            CreatedAt = time.GetUtcNow(),
        };
        await using (var scope = scopes.CreateAsyncScope())
        {
            var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
            db.Add(song);
            await db.SaveChangesAsync(ct);
        }

        tasks.Run(task.Id, (progress, token) => RunAsync(song, request, progress, token));
        return song;
    }

    /// <summary>
    /// The ABC score alone, as a Batch task with no record: the score is in the <c>resultJson</c> of the task
    /// (<c>{ abcScore, seed, metricsJson }</c>). The caller may edit it and give it to a song.
    /// </summary>
    public async Task<TaskInfo> StartScoreAsync(Guid accountId, ScoreBody body, CancellationToken ct)
    {
        var check = Validate(body.Lyrics ?? "", body.Style, null, body.ChainOfThought, null, null, body.Seed);
        if (check.Cot == "off")
        {
            throw new MusicException(400, "With chainOfThought 'off' the model writes no score: use 'full' or 'melody'.");
        }

        var route = await models.ResolveAsync(body.Model, ct);
        var request = new ScoreRequest { Model = route.ModelId, Lyrics = check.Lyrics, Style = check.Style, ChainOfThought = CotOf(check.Cot) };
        if (check.Seed is { } seed)
        {
            request.Seed = (ulong)seed;
        }

        var task = await tasks.CreateAsync(accountId, MusicModule.ModuleId, "score", TaskPriority.Batch, ct);
        tasks.Run(task.Id, (progress, token) => RunScoreAsync(accountId, route, request, progress, token));
        return task;
    }

    public async Task<IReadOnlyList<Song>> ListAsync(Guid accountId, string? state, int? limit, int? offset, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var rows = db.Set<Song>().OwnedBy(accountId);
        if (state is { Length: > 0 })
        {
            var parsed = Enum.TryParse<JobState>(state, ignoreCase: true, out var s) && Enum.IsDefined(s) ? s : throw new MusicException(400, "Unknown state.");
            rows = rows.Where(x => x.State == parsed);
        }

        // Offset paging: 50 rows by default, 200 at most.
        return await rows.OrderByDescending(x => x.CreatedAt).Skip(Math.Max(offset ?? 0, 0)).Take(Math.Clamp(limit ?? 50, 1, 200)).ToListAsync(ct);
    }

    public Task<Song> GetAsync(Guid accountId, Guid id, CancellationToken ct) => FindAsync(accountId, id, ct);

    /// <summary>
    /// Deletes the record and its audio from the library, like an image generation. An unfinished song is cancelled first, which frees
    /// the engine. Audio that another song also holds (same bytes) stays; audio a playlist uses refuses with 409.
    /// </summary>
    public async Task DeleteAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var song = await db.Set<Song>().OwnedBy(accountId).FirstOrDefaultAsync(s => s.Id == id, ct) ?? throw new MusicException(404, "Song not found.");
        await EnsureNotUsedElsewhereAsync(db, accountId, song, ct);

        await tasks.CancelAsync(song.TaskId, ct);
        // The audio that arrived while the task was being cancelled.
        await db.Entry(song).ReloadAsync(ct);
        await EnsureNotUsedElsewhereAsync(db, accountId, song, ct);
        db.Remove(song);
        await db.SaveChangesAsync(ct);
        if (song.MediaId is { } mediaId && !await HeldByOtherAsync(db, accountId, id, mediaId, ct))
        {
            await media.DeleteAsync(accountId, mediaId, ct);
        }
    }

    /// <summary>The title a song gets as a playlist track: the first line of the lyrics that is not a section tag, else "Song".</summary>
    internal static string DefaultTitle(Song song)
    {
        foreach (var line in song.Lyrics.Split('\n'))
        {
            var text = Chapters.OneLine(line);
            if (text.Length > 0 && !text.StartsWith('['))
            {
                return text.Length <= 80 ? text : text[..80].TrimEnd();
            }
        }

        return "Song";
    }

    private async Task<Song> FindAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        return await db.Set<Song>().OwnedBy(accountId).FirstOrDefaultAsync(s => s.Id == id, ct) ?? throw new MusicException(404, "Song not found.");
    }

    private async Task EnsureNotUsedElsewhereAsync(BrainDbContext db, Guid accountId, Song song, CancellationToken ct)
    {
        if (song.MediaId is not { } mediaId || await HeldByOtherAsync(db, accountId, song.Id, mediaId, ct))
        {
            return;
        }

        foreach (var usage in usages.Where(u => u is not MusicModule.SongMediaUsage))
        {
            if (await usage.IsUsedAsync(accountId, mediaId, ct))
            {
                throw new MusicException(409, "The audio of this song is used (by a playlist, for instance). Release it first.");
            }
        }
    }

    /// <summary>The same bytes can belong to two songs (one library row per account and content).</summary>
    private static async Task<bool> HeldByOtherAsync(BrainDbContext db, Guid accountId, Guid songId, Guid mediaId, CancellationToken ct) =>
        await db.Set<Song>().OwnedBy(accountId).AnyAsync(s => s.Id != songId && s.MediaId == mediaId, ct);

    private static Checked Validate(string? lyrics, string? style, string? abc, string? cot, int? steps, float? cfg, long? seed)
    {
        lyrics = lyrics?.Trim() ?? "";
        style = style?.Trim() ?? "";
        abc = string.IsNullOrWhiteSpace(abc) ? null : abc.Trim();
        var chain = string.IsNullOrWhiteSpace(cot) ? "full" : cot.Trim().ToLowerInvariant();
        if (style.Length == 0)
        {
            throw new MusicException(400, "The style is required: genre, mood, instruments, voice.");
        }

        if (style.Length > MaxStyle)
        {
            throw new MusicException(400, $"The style has at most {MaxStyle} characters.");
        }

        if (lyrics.Length > MaxLyrics)
        {
            throw new MusicException(400, $"The lyrics have at most {MaxLyrics} characters.");
        }

        if (!ChainsOfThought.Contains(chain))
        {
            throw new MusicException(400, "'chainOfThought' is full, melody or off.");
        }

        if (abc is { Length: > MaxAbc })
        {
            throw new MusicException(400, $"The ABC score has at most {MaxAbc} characters.");
        }

        if (abc is not null && chain == "off")
        {
            throw new MusicException(400, "An ABC score cannot guide a song with chainOfThought 'off'.");
        }

        if (steps is < MinSteps or > MaxSteps)
        {
            throw new MusicException(400, $"'steps' must be between {MinSteps} and {MaxSteps}.");
        }

        if (cfg is { } c && !(float.IsFinite(c) && c is >= 1 and <= 3))
        {
            throw new MusicException(400, "'cfg' must be between 1 and 3.");
        }

        if (seed is < 0)
        {
            throw new MusicException(400, "The seed must not be negative.");
        }

        return new Checked(lyrics, style, abc, chain, steps ?? DefaultSteps, cfg, seed);
    }

    /// <summary>The engine's remarks on the lyrics: <c>warnings</c> of its metrics JSON, when there is one.</summary>
    private static List<string> WarningsOf(string metricsJson)
    {
        try
        {
            using var doc = JsonDocument.Parse(metricsJson);
            return doc.RootElement.ValueKind == JsonValueKind.Object && doc.RootElement.TryGetProperty("warnings", out var w) && w.ValueKind == JsonValueKind.Array
                ? [.. w.EnumerateArray().Where(x => x.ValueKind == JsonValueKind.String).Select(x => x.GetString()!)]
                : [];
        }
        catch (JsonException)
        {
            return [];
        }
    }

    private static Cot CotOf(string cot) => cot switch
    {
        "melody" => Cot.Melody,
        "off" => Cot.Off,
        _ => Cot.Full,
    };

    private static (long Done, string Stage) Map(double done, double total, string stage)
    {
        var fraction = total > 0 ? Math.Clamp(done / total, 0, 1) : 0;
        var (from, to) = Ranges.GetValueOrDefault(stage, (3, 96));
        return ((long)(from + fraction * (to - from)), stage.ToLowerInvariant());
    }

    private async Task<string?> RunAsync(Song song, SongRequest request, ITaskProgress progress, CancellationToken ct)
    {
        var shortId = song.Id.ToString("N")[..8];
        try
        {
            await Update(song.Id, s => s.State = JobState.Running);
            await progress.ReportAsync(0, 100, "queued");
            SongResult? result = null;
            await using (var lease = await scheduler.AcquireAsync(new WorkRequest(Guid.NewGuid(), MusicModule.ModuleId, song.EngineId, song.ModelId, WorkPriority.Batch, song.AccountId), ct))
            {
                using var channel = UdsChannelFactory.Create(lease.Instance.SocketPath);
                using var call = new MusicGrpc.MusicClient(channel).GenerateSong(request, cancellationToken: ct);
                await foreach (var ev in call.ResponseStream.ReadAllAsync(ct))
                {
                    switch (ev.EventCase)
                    {
                        case SongEvent.EventOneofCase.Progress:
                            var (done, stage) = Map(ev.Progress.Done, ev.Progress.Total, ev.Progress.Stage);
                            await progress.ReportAsync(done, 100, stage);
                            break;
                        case SongEvent.EventOneofCase.Result:
                            result = ev.Result;
                            break;
                    }
                }
            }

            if (result is null || !File.Exists(request.OutputPath))
            {
                throw new InvalidOperationException("The engine finished without writing a song.");
            }

            await progress.ReportAsync(98, 100, "import");
            var stored = await media.ImportFileAsync(song.AccountId, request.OutputPath, $"song-{shortId}.wav", ct);
            var kept = await Update(song.Id, s =>
            {
                s.MediaId = stored.Id;
                s.DurationSeconds = result.DurationSeconds > 0 ? result.DurationSeconds : stored.DurationSeconds;
                s.Seed = unchecked((long)result.Seed);
                s.WarningsJson = JsonSerializer.Serialize(WarningsOf(result.MetricsJson));
                s.AbcScore = string.IsNullOrWhiteSpace(result.AbcScore) ? s.AbcScore : result.AbcScore;
            });
            if (kept is null)
            {
                // The song was deleted while its audio was on its way.
                await media.DeleteAsync(song.AccountId, stored.Id, CancellationToken.None);
            }

            var json = JsonSerializer.Serialize(
                new { songId = song.Id, mediaId = kept?.MediaId, durationSeconds = kept?.DurationSeconds, seed = kept?.Seed, abcScore = kept?.AbcScore, metricsJson = result.MetricsJson },
                Views.Json);
            await progress.ReportAsync(100, 100, "done");
            // The task ends first: a finished song always has a finished task.
            await tasks.CompleteAsync(song.TaskId, json, CancellationToken.None);
            await Update(song.Id, s => s.State = JobState.Succeeded);
            return json;
        }
        catch (Exception) when (ct.IsCancellationRequested)
        {
            await Update(song.Id, s => s.State = JobState.Cancelled);
            throw new OperationCanceledException(ct);
        }
        catch (Exception ex)
        {
            var message = ex is RpcException rpc ? rpc.Status.Detail : ex.Message;
            await tasks.FailAsync(song.TaskId, message, CancellationToken.None);
            await Update(song.Id, s =>
            {
                s.State = JobState.Failed;
                s.Error = message;
            });
            throw;
        }
        finally
        {
            // The engine's file when it was not imported (failure, cancel); an imported file was moved away.
            File.Delete(request.OutputPath);
        }
    }

    private async Task<string?> RunScoreAsync(Guid accountId, MusicRoute route, ScoreRequest request, ITaskProgress progress, CancellationToken ct)
    {
        await progress.ReportAsync(0, 100, "queued");
        ScoreResult? result = null;
        await using (var lease = await scheduler.AcquireAsync(new WorkRequest(Guid.NewGuid(), MusicModule.ModuleId, route.EngineId, route.ModelId, WorkPriority.Batch, accountId), ct))
        {
            using var channel = UdsChannelFactory.Create(lease.Instance.SocketPath);
            using var call = new MusicGrpc.MusicClient(channel).GenerateScore(request, cancellationToken: ct);
            await foreach (var ev in call.ResponseStream.ReadAllAsync(ct))
            {
                switch (ev.EventCase)
                {
                    case ScoreEvent.EventOneofCase.Progress:
                        var (done, stage) = Map(ev.Progress.Done, ev.Progress.Total, ev.Progress.Stage);
                        await progress.ReportAsync(done, 100, stage);
                        break;
                    case ScoreEvent.EventOneofCase.Result:
                        result = ev.Result;
                        break;
                }
            }
        }

        if (result is null || string.IsNullOrWhiteSpace(result.AbcScore))
        {
            throw new InvalidOperationException("The engine finished without writing a score.");
        }

        await progress.ReportAsync(100, 100, "done");
        return JsonSerializer.Serialize(new { abcScore = result.AbcScore, seed = unchecked((long)result.Seed), metricsJson = result.MetricsJson }, Views.Json);
    }

    /// <summary>Applies a change to the record; null when it no longer exists.</summary>
    private async Task<Song?> Update(Guid id, Action<Song> change)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        if (await db.Set<Song>().IgnoreQueryFilters().FirstOrDefaultAsync(s => s.Id == id) is not { } song)
        {
            return null;
        }

        change(song);
        if (song.State is JobState.Succeeded or JobState.Failed or JobState.Cancelled)
        {
            song.EndedAt = time.GetUtcNow();
        }

        await db.SaveChangesAsync();
        return song;
    }
}

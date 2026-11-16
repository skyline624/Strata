#pragma warning disable CA1707 // MCP tool arguments are snake_case on the wire, like the OpenAI API.
using System.ComponentModel;
using System.Text.Json;
using Microsoft.AspNetCore.Authorization;
using Microsoft.EntityFrameworkCore;
using ModelContextProtocol;
using ModelContextProtocol.Server;
using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Video;
using ServeurIa.Modules.Video.Domain;

namespace ServeurIa.Brain.Mcp;

public sealed record StartedJob(
    [property: Description("Id of the sequence or montage. Poll video_list_sequences, or the task, until its state is Succeeded or Failed.")] Guid Id,
    [property: Description("Id of the task that reports progress (GET /api/tasks/{id}).")] Guid TaskId,
    string State);

public sealed record SequenceSummary(
    Guid Id,
    string Model,
    string Mode,
    [property: Description("Queued, Running, Succeeded, Failed or Cancelled.")] string State,
    string? Prompt,
    [property: Description("Library id of the video once the sequence has succeeded.")] Guid? MediaId,
    [property: Description("Where the video can be downloaded, with HTTP Range.")] string? MediaUrl,
    long? Seed,
    string? Error,
    DateTimeOffset CreatedAt);

public sealed record SequenceList(IReadOnlyList<SequenceSummary> Sequences);

public sealed record MontageClipArg(
    [property: Description("A succeeded sequence. Give this or media_id.")] Guid? Sequence_id = null,
    [property: Description("A video of the library. Give this or sequence_id.")] Guid? Media_id = null,
    [property: Description("How the clip comes in after the previous one: 'cut' (default) or 'fade'.")] string? Transition = null,
    [property: Description("Length of the fade in seconds (default 1).")] double? Transition_seconds = null);

/// <summary>Video generation, the sequence library and montages. Same services as <c>/api/video</c>; generation is asynchronous.</summary>
[McpServerToolType]
[Authorize(Policy = Scopes.PolicyPrefix + Scopes.Video)]
public sealed class VideoTools(SequenceService sequences, MontageService montages, BrainDbContext db, ICurrentAccount current)
{
    [McpServerTool(Name = "video_generate", Title = "Generate a video sequence", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description("Start the generation of a video sequence (picture and sound) from a text prompt, optionally from a first and last frame or as the continuation of a previous sequence. It returns at once: a sequence takes minutes. Poll video_list_sequences until the state is Succeeded; the video is then at its media_url.")]
    public Task<StartedJob> GenerateVideo(
        [Description("What the sequence shows and sounds like.")] string prompt,
        [Description("Video model id (for example minimax-h3 or ltx-2.5). Omit for the first available one.")] string? model = null,
        [Description("What to avoid.")] string? negative_prompt = null,
        [Description("Id of a succeeded sequence this one continues without a cut.")] Guid? continue_from_sequence_id = null,
        [Description("Library id of an image used as the first frame.")] Guid? first_frame_media_id = null,
        [Description("Library id of an image used as the last frame.")] Guid? last_frame_media_id = null,
        [Description("Width in pixels. Omit for the model default.")] uint? width = null,
        [Description("Height in pixels. Omit for the model default.")] uint? height = null,
        [Description("Number of frames; the engine rounds it to its grid. Omit for the model default.")] uint? frames = null,
        [Description("Frames per second. Omit for the model default.")] uint? fps = null,
        [Description("Denoising steps. Omit for the model default.")] uint? steps = null,
        [Description("Seed for a repeatable result. Omit for a random one.")] long? seed = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var body = new SequenceBody(
                Model: model,
                Prompt: prompt,
                NegativePrompt: negative_prompt,
                FirstFrameMediaId: first_frame_media_id,
                LastFrameMediaId: last_frame_media_id,
                ParentSequenceId: continue_from_sequence_id,
                Width: width,
                Height: height,
                Frames: frames,
                Fps: fps,
                Steps: steps,
                Seed: seed);
            var sequence = await sequences.StartAsync(current.AccountId!.Value, body, ct);
            return new StartedJob(sequence.Id, sequence.TaskId, sequence.State.ToString());
        });

    [McpServerTool(Name = "video_list_sequences", Title = "List video sequences", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("List the video sequences of the account, newest first, with their state and, once done, the URL of the video.")]
    public Task<SequenceList> ListSequences(
        [Description("Only this state: Queued, Running, Succeeded, Failed or Cancelled.")] string? state = null,
        [Description("How many to return, 1 to 100. Default 20.")] int limit = 20,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var rows = db.Set<Sequence>().AsQueryable();
            if (state is { Length: > 0 })
            {
                var parsed = Enum.TryParse<JobState>(state, ignoreCase: true, out var s) && Enum.IsDefined(s) ? s : throw new McpException("Unknown state.");
                rows = rows.Where(x => x.State == parsed);
            }

            var list = await rows.OrderByDescending(x => x.CreatedAt).Take(Math.Clamp(limit, 1, 100)).ToListAsync(ct);
            return new SequenceList([.. list.Select(x => new SequenceSummary(
                x.Id,
                x.ModelId,
                x.Mode.ToString().ToLowerInvariant(),
                x.State.ToString(),
                PromptOf(x),
                x.MediaId,
                x.MediaId is { } media ? $"/api/media/{media}" : null,
                x.Seed,
                x.Error,
                x.CreatedAt))]);
        });

    [McpServerTool(Name = "video_create_montage", Title = "Create a montage", Destructive = false, OpenWorld = false, UseStructuredContent = true)]
    [Description("Join sequences or library videos into one video, with cuts or cross-fades and an optional music track, in 720p or 1080p H.264 + AAC. It runs on the CPU and returns at once; the result appears as media_id of the montage (GET /api/video/montages/{id}).")]
    public Task<StartedJob> CreateMontage(
        [Description("The clips, in order.")] MontageClipArg[] clips,
        [Description("Name of the montage.")] string? name = null,
        [Description("Library id of an audio file mixed under the clips.")] Guid? music_media_id = null,
        [Description("'720p' (default) or '1080p'.")] string? profile = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var montage = await montages.StartAsync(
                current.AccountId!.Value,
                new MontageBody(name, [.. clips.Select(c => new MontageItemBody(c.Sequence_id, c.Media_id, c.Transition, c.Transition_seconds))], music_media_id, profile),
                ct);
            return new StartedJob(montage.Id, montage.TaskId, montage.State.ToString());
        });

    private static string? PromptOf(Sequence sequence)
    {
        using var doc = JsonDocument.Parse(sequence.ParamsJson);
        return doc.RootElement.TryGetProperty("prompt", out var p) ? p.GetString() : null;
    }
}

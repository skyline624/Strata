using System.Text.Json;
using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;

namespace ServeurIa.Modules.Music.Domain;

/// <summary>
/// A playlist being rebuilt: tracks with their takes, the assembled audio, then the YouTube publication (background, video,
/// thumbnail, texts). Everything lives on the server. Each job (assembly, video, drafting) keeps its last task, state and error.
/// </summary>
public sealed class Playlist : IAccountOwned
{
    public const string DefaultThumbnailColor = "#ff3ec8";

    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string Name { get; set; } = "";

    /// <summary>What the playlist comes from, as plain text: the original video's URL, then its title and description. The first line is the title.</summary>
    public string Source { get; set; } = "";

    // Assembly
    public string AssemblyFormat { get; set; } = "mp3";

    public double FadeSeconds { get; set; }

    public Guid? AssemblyMediaId { get; set; }

    /// <summary>One <c>MM:SS title</c> line per track, written by the assembly and editable.</summary>
    public string ChaptersText { get; set; } = "";

    public JobState? AssemblyState { get; set; }

    public Guid? AssemblyTaskId { get; set; }

    public string? AssemblyError { get; set; }

    // Publication
    public string VideoTitle { get; set; } = "";

    /// <summary>JSON <c>string[]</c>: video titles proposed by the model.</summary>
    public string VideoTitleProposalsJson { get; set; } = "[]";

    public string Description { get; set; } = "";

    public string ScenePrompt { get; set; } = "";

    public string MotionPrompt { get; set; } = "";

    public Guid? BackgroundMediaId { get; set; }

    /// <summary><c>xfade</c>, <c>pingpong</c> or <c>plain</c>.</summary>
    public string LoopMode { get; set; } = "xfade";

    public double LoopFadeSeconds { get; set; } = 1;

    public string ThumbnailTitle { get; set; } = "";

    public string ThumbnailSubtitle { get; set; } = "";

    public string ThumbnailColor { get; set; } = DefaultThumbnailColor;

    /// <summary><c>top</c>, <c>center</c> or <c>bottom</c>.</summary>
    public string ThumbnailPosition { get; set; } = "bottom";

    public Guid? ThumbnailMediaId { get; set; }

    public Guid? VideoMediaId { get; set; }

    public JobState? VideoState { get; set; }

    public Guid? VideoTaskId { get; set; }

    public string? VideoError { get; set; }

    public JobState? DraftState { get; set; }

    public Guid? DraftTaskId { get; set; }

    public string? DraftError { get; set; }

    public DateTimeOffset CreatedAt { get; set; }

    public DateTimeOffset UpdatedAt { get; set; }

    public List<string> VideoTitleProposals
    {
        get => JsonSerializer.Deserialize<List<string>>(VideoTitleProposalsJson) ?? [];
        set => VideoTitleProposalsJson = JsonSerializer.Serialize(value);
    }
}

/// <summary>A track of a playlist: its takes (audio files of the media library) and the one that is retained for the assembly.</summary>
public sealed class PlaylistTrack : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public Guid PlaylistId { get; set; }

    /// <summary>0-based order in the playlist; kept contiguous.</summary>
    public int Position { get; set; }

    /// <summary>The title in the new playlist (and in the chapters).</summary>
    public string Title { get; set; } = "";

    /// <summary>The title in the source playlist; the model must not reuse it.</summary>
    public string OriginalTitle { get; set; } = "";

    public string Artist { get; set; } = "";

    /// <summary>Free notes; also the description of the sound given to the model when it drafts titles.</summary>
    public string Notes { get; set; } = "";

    /// <summary>JSON <c>Guid[]</c>: library audio files, in the order they were added.</summary>
    public string TakesJson { get; set; } = "[]";

    public Guid? RetainedTakeMediaId { get; set; }

    /// <summary>JSON <c>string[]</c>: titles proposed by the model.</summary>
    public string TitleProposalsJson { get; set; } = "[]";

    public List<Guid> Takes
    {
        get => JsonSerializer.Deserialize<List<Guid>>(TakesJson) ?? [];
        set => TakesJson = JsonSerializer.Serialize(value);
    }

    public List<string> TitleProposals
    {
        get => JsonSerializer.Deserialize<List<string>>(TitleProposalsJson) ?? [];
        set => TitleProposalsJson = JsonSerializer.Serialize(value);
    }
}

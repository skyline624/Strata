using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;

namespace ServeurIa.Modules.Search.Domain;

/// <summary>
/// One research: the question, how it was run, and what came out. <see cref="SourcesJson"/> is the list of the pages the answer was
/// written from (see <c>SourceDto</c>), numbered as in the answer's <c>[n]</c> citations; <see cref="WarningsJson"/> lists what the
/// citation check found; <see cref="TimingsJson"/> holds the duration of each stage in milliseconds.
/// </summary>
public sealed class Research : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }
    public Guid? SessionRootId { get; set; }

    public string Question { get; set; } = "";

    /// <summary><c>speed</c>, <c>balanced</c> or <c>quality</c>.</summary>
    public string Mode { get; set; } = "balanced";

    /// <summary>JSON array of the kinds of sources asked: <c>web</c>, <c>academic</c>, <c>discussions</c>.</summary>
    public string SourceKindsJson { get; set; } = "[\"web\"]";

    public string? Instructions { get; set; }

    /// <summary>ISO 639-1 code of the language of the question (and of the answer).</summary>
    public string? Language { get; set; }

    public JobState State { get; set; }

    public Guid TaskId { get; set; }

    public string? Answer { get; set; }

    public string SourcesJson { get; set; } = "[]";

    public string WarningsJson { get; set; } = "[]";

    public string TimingsJson { get; set; } = "{}";

    /// <summary>JSON of the queries sent and the pages read (see <c>ResearchTraceView</c>), updated while the research runs.</summary>
    public string TraceJson { get; set; } = "{\"queries\":[],\"pages\":[]}";

    /// <summary>The answer as written so far, while the research is in its write stage; null before and after.</summary>
    public string? PartialAnswer { get; set; }

    public DateTimeOffset CreatedAt { get; set; }

    public DateTimeOffset? EndedAt { get; set; }

    public string? Error { get; set; }
}

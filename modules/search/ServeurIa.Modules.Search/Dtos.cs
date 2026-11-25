using System.Text.Json;
using System.Text.Json.Serialization;
using ServeurIa.Modules.Search.Agent;
using ServeurIa.Modules.Search.Domain;

namespace ServeurIa.Modules.Search;

/// <summary>Raw web search. <c>Categories</c> accepts <c>web</c>, <c>academic</c>, <c>discussions</c>, <c>it</c>, <c>news</c>, <c>onion</c> (or SearXNG's own names).</summary>
public sealed record QueryBody(string? Query = null, int? MaxResults = null, string? Language = null, List<string>? Categories = null, string? TimeRange = null, int? Page = null);

public sealed record QueryResultDto(string Title, string Url, string Snippet, string? Engine, string? PublishedDate);

/// <summary>The structured feedback of a search: total result count, search duration, SearXNG's own corrections and suggestions.</summary>
public sealed record QueryMetaDto(int? NumberOfResults, int? QueryDurationMs, string? Corrections, IReadOnlyList<string>? Suggestions);

public sealed record QueryResponseDto(IReadOnlyList<QueryResultDto> Results, IReadOnlyList<string> UnresponsiveEngines, QueryMetaDto? Meta = null);

/// <summary><c>Render</c>: true forces the browser, false forbids it, null uses it when the readable text is short.</summary>
public sealed record FetchBody(string? Url = null, int? MaxChars = null, string? Format = null, bool? Render = null);

public sealed record ResearchBody(string? Question = null, string? Mode = null, List<string>? Sources = null, string? Instructions = null, string? Language = null);

/// <summary>A source of the answer. <c>Kind</c>: html, pdf or text; <c>Rendered</c>: the page needed the JavaScript browser.</summary>
public sealed record SourceDto(int Index, string Title, string Url, string Snippet, bool Cited, bool Rendered = false, string Kind = "html", string ContentType = "text/html");

public sealed record ResearchDto(
    Guid Id,
    string Question,
    string Mode,
    IReadOnlyList<string> Sources,
    string? Instructions,
    string? Language,
    string State,
    Guid TaskId,
    string? Answer,
    IReadOnlyList<SourceDto> References,
    IReadOnlyList<string> Warnings,
    IReadOnlyDictionary<string, long> Timings,
    ResearchTraceView Trace,
    string? PartialAnswer,
    DateTimeOffset CreatedAt,
    DateTimeOffset? EndedAt,
    string? Error,
    Guid? SessionRootId);

/// <summary>What the module can do right now. <c>Status</c>: <c>ok</c>, <c>degraded</c> (something is missing or unreachable) or <c>disabled</c> (no SearXNG).</summary>
public sealed record SearchHealth(string Status, ProviderStatus Searxng, BrowserStatus Browser, IReadOnlyList<string> RecentUnresponsiveEngines, LlmStatus Llm, TorStatus Tor);

/// <summary>The Tor proxy the engines go through. <c>Reachable</c> is a raw connection check on the proxy's port, not a circuit test.</summary>
public sealed record TorStatus(bool Configured, bool Reachable, string? Error);

/// <summary>The language model the research uses (any LLM engine the scheduler picks). <c>State</c>: Ready, Starting, NotLoaded (installed, not running) or Unavailable (no LLM engine).</summary>
public sealed record LlmStatus(string? Model, string State);

public sealed record ProviderStatus(bool Configured, bool Reachable, string? Error, IReadOnlyList<string> Engines);

/// <summary><c>State</c>: Ready, Unreachable or NotConfigured.</summary>
public sealed record BrowserStatus(bool Configured, bool Reachable, string State = "NotConfigured");

public static class Views
{
    public static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web) { DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull };

    public static ResearchDto ToDto(Research r) => new(
        r.Id,
        r.Question,
        r.Mode,
        JsonSerializer.Deserialize<List<string>>(r.SourceKindsJson) ?? [],
        r.Instructions,
        r.Language,
        r.State.ToString(),
        r.TaskId,
        r.Answer,
        JsonSerializer.Deserialize<List<SourceDto>>(r.SourcesJson, Json) ?? [],
        JsonSerializer.Deserialize<List<string>>(r.WarningsJson) ?? [],
        JsonSerializer.Deserialize<Dictionary<string, long>>(r.TimingsJson) ?? [],
        JsonSerializer.Deserialize<ResearchTraceView>(r.TraceJson, Json) ?? ResearchTraceView.Empty,
        r.PartialAnswer,
        r.CreatedAt,
        r.EndedAt,
        r.Error,
        r.SessionRootId);

    public static SourceDto ToDto(ResearchSource s) => new(s.Index, s.Title, s.Url, s.Snippet, s.Cited, s.Rendered, s.Kind, s.ContentType);
}

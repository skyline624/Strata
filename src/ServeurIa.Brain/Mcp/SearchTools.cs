#pragma warning disable CA1707 // MCP tool arguments are snake_case on the wire, like the OpenAI API.
using System.ComponentModel;
using Microsoft.AspNetCore.Authorization;
using Microsoft.Extensions.Options;
using ModelContextProtocol;
using ModelContextProtocol.Server;
using ServeurIa.Core.Access;
using ServeurIa.Core.Tasks;
using ServeurIa.Modules.Search;
using ServeurIa.Modules.Search.Agent;
using ServeurIa.Modules.Search.Domain;
using ServeurIa.Modules.Search.Pages;

namespace ServeurIa.Brain.Mcp;

public sealed record WebSearchResult(
    string Title,
    string Url,
    [property: Description("What the search engine shows under the title.")] string Snippet,
    string? Engine,
    string? PublishedDate);

public sealed record WebSearchResponse(
    IReadOnlyList<WebSearchResult> Results,
    [property: Description("Engines that did not answer this time (timeout, captcha...).")] IReadOnlyList<string> UnresponsiveEngines,
    [property: Description("Total number of results found by the engines, when SearXNG reports it.")] int? NumberOfResults = null,
    [property: Description("How long the whole search took in milliseconds, when SearXNG reports it.")] int? QueryDurationMs = null,
    [property: Description("What SearXNG corrected about the query itself, when it did.")] string? Corrections = null,
    [property: Description("Suggested queries returned by SearXNG.")] IReadOnlyList<string>? Suggestions = null);

public sealed record ResearchSourceInfo(
    [property: Description("The n of the [n] citations of the answer.")] int Index,
    string Title,
    string Url,
    string Snippet,
    [property: Description("False when the answer does not cite this source.")] bool Cited);

public sealed record ResearchOutcome(
    Guid Id,
    [property: Description("Id of the task (GET /api/tasks/{id}).")] Guid TaskId,
    [property: Description("Queued, Running, Succeeded, Failed or Cancelled. While it is not final, call get_research with the id.")] string State,
    string? Answer,
    IReadOnlyList<ResearchSourceInfo> Sources,
    [property: Description("What the citation check found: removed citations, paragraphs without a source.")] IReadOnlyList<string> Warnings,
    string? Error);

public sealed record RechercherSource(string Title, string Url, [property: Description("At most 300 characters.")] string Snippet);

public sealed record RechercherResult(
    string? Answer,
    IReadOnlyList<RechercherSource> Sources,
    [property: Description("Set when the research is not finished: ask get_research with it.")] Guid? ResearchId,
    string? Error);

/// <summary>Web search, page reading and the research agent. Same services as <c>/api/search</c>; every tool is read-only.</summary>
[McpServerToolType]
[Authorize(Policy = Scopes.PolicyPrefix + Scopes.Search)]
public sealed class SearchTools(SearchService search, ResearchService research, ICurrentAccount current, IOptions<SearchOptions> options)
{
    [McpServerTool(Name = "web_search", Title = "Search the web", ReadOnly = true, Idempotent = true, OpenWorld = true, UseStructuredContent = true)]
    [Description("Search the web (SearXNG) and list the results: title, address and the snippet of the engine. No language model is involved and no page is read; use fetch_page to read one, or research for a written, cited answer.")]
    public Task<WebSearchResponse> WebSearch(
        [Description("What to search for.")] string query,
        [Description("How many results, 1 to 50. Default 10.")] int? max_results = null,
        [Description("Language of the results: 'fr', 'en', 'fr-FR' or 'all'. Default: the engines' own choice.")] string? language = null,
        [Description("Categories: web, academic, discussions, it, news, onion. Default web.")] List<string>? categories = null,
        [Description("Only results from the last day, week, month or year.")] string? time_range = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var response = await search.QueryAsync(new QueryBody(query, max_results, language, categories, time_range), ct);
            return new WebSearchResponse(
                [.. response.Results.Select(r => new WebSearchResult(r.Title, r.Url, r.Snippet, r.Engine, r.PublishedDate))],
                response.UnresponsiveEngines,
                response.Meta?.NumberOfResults,
                response.Meta?.QueryDurationMs,
                response.Meta?.Corrections,
                response.Meta?.Suggestions);
        });

    [McpServerTool(Name = "fetch_page", Title = "Read a web page", ReadOnly = true, Idempotent = true, OpenWorld = true, UseStructuredContent = true)]
    [Description("Read one web page or PDF and return its readable content as markdown (or plain text). Only public internet addresses work. A page that needs JavaScript is rendered in a browser when its plain text is nearly empty.")]
    public Task<PageContent> FetchPage(
        [Description("Address of the page (http or https).")] string url,
        [Description("Cut the content after this many characters. Default 20000.")] int? max_chars = null,
        [Description("'markdown' (default) or 'text'.")] string? format = null,
        [Description("true forces the JavaScript browser, false forbids it. Default: only when the page is nearly empty without it.")] bool? render = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(() => search.FetchAsync(new FetchBody(url, max_chars, format, render), current.AccountId?.ToString("N"), ct));

    [McpServerTool(Name = "research", Title = "Research a question on the web", Destructive = false, OpenWorld = true, UseStructuredContent = true)]
    [Description("Research a question: plan queries, search, read the best pages, and write an answer in the language of the question with [n] citations that point to the returned sources. It is a task: if it finishes within wait_seconds you get the answer, otherwise the id to give to get_research. Modes: speed (about a minute), balanced, quality.")]
    public Task<ResearchOutcome> Research(
        [Description("The question.")] string question,
        [Description("speed, balanced (default) or quality.")] string? mode = null,
        [Description("Where to look: web, academic, discussions, onion. Default web.")] List<string>? sources = null,
        [Description("Style, language or angle of the answer.")] string? instructions = null,
        [Description("How long to wait for the answer, 0 to 600 seconds. Default 60.")] int wait_seconds = 60,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var started = await research.StartAsync(current.AccountId!.Value, new ResearchBody(question, mode, sources, instructions), ct);
            return Outcome(await research.WaitAsync(started, Math.Clamp(wait_seconds, 0, 600), ct));
        });

    [McpServerTool(Name = "get_research", Title = "Get a research", ReadOnly = true, OpenWorld = false, UseStructuredContent = true)]
    [Description("The state, answer and sources of a research started with research.")]
    public Task<ResearchOutcome> GetResearch(
        [Description("Id returned by research.")] Guid id,
        [Description("Wait up to this many seconds for it to finish, 0 to 600. Default 0.")] int wait_seconds = 0,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var found = await research.GetAsync(id, ct);
            return found is null || found.AccountId != current.AccountId
                ? throw new McpException("Not found")
                : Outcome(await research.WaitAsync(found, Math.Clamp(wait_seconds, 0, 600), ct));
        });

    [McpServerTool(Name = "rechercher_web", Title = "Search the web and answer (old name)", Destructive = false, OpenWorld = true, UseStructuredContent = true)]
    [Description("Old name of research, kept for existing clients, with its old arguments: a written answer with cited sources. Waits for the answer (up to five minutes).")]
    public Task<RechercherResult> RechercherWeb(
        [Description("The question.")] string question,
        [Description("speed, balanced (default) or quality.")] string? mode = null,
        [Description("web, academic, discussions or onion. Default web.")] List<string>? sources = null,
        [Description("Style, language or angle of the answer.")] string? consignes = null,
        CancellationToken ct = default) =>
        ToolErrors.GuardAsync(async () =>
        {
            var started = await research.StartAsync(current.AccountId!.Value, new ResearchBody(question, mode, sources, consignes), ct);
            var done = await research.WaitAsync(started, options.Value.AliasWaitSeconds, ct);
            var outcome = Outcome(done);
            return new RechercherResult(
                outcome.Answer,
                [.. outcome.Sources.Select(s => new RechercherSource(s.Title, s.Url, s.Snippet.Length <= 300 ? s.Snippet : s.Snippet[..300]))],
                done.State is JobState.Succeeded ? null : done.Id,
                outcome.Error);
        });

    private static ResearchOutcome Outcome(Research r)
    {
        var dto = Views.ToDto(r);
        return new ResearchOutcome(
            dto.Id,
            dto.TaskId,
            dto.State,
            dto.Answer,
            [.. dto.References.Select(s => new ResearchSourceInfo(s.Index, s.Title, s.Url, s.Snippet, s.Cited))],
            dto.Warnings,
            dto.Error);
    }
}

using System.Globalization;
using System.Net;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Web;

namespace ServeurIa.Modules.Osint;

public sealed record OsintDocument(Guid Id, string Url, string Text, DateTimeOffset AddedAt);
public sealed record OsintDocumentBody(string? Url);

public sealed class OsintDocuments(IHttpClientFactory clients, IWebFetcher fetcher, IOptions<OsintOptions> options, TimeProvider time) : IDisposable
{
    private const string Collection = "collections/osint_pages";
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);
    private readonly SemaphoreSlim _setup = new(1, 1);
    private bool _ready;

    public async Task<OsintDocument> AddAsync(Guid accountId, string? url, CancellationToken ct)
    {
        EnsureConfigured();
        if (url is not { Length: > 0 and <= 2048 } || !Uri.TryCreate(url, UriKind.Absolute, out var uri)
            || uri.Scheme is not ("http" or "https") || uri.UserInfo.Length != 0)
        {
            throw new OsintException(400, "Enter a public HTTP or HTTPS page URL.");
        }

        FetchedPage page;
        try
        {
            page = await fetcher.FetchAsync(uri, new FetchOptions
            {
                RespectRobots = true,
                PolitePerHost = true,
                RateKey = accountId.ToString("N"),
                MaxBytes = 256 * 1024,
                ContentTypes = ["text/html", "application/xhtml+xml"],
            }, ct);
        }
        catch (WebFetchException ex)
        {
            throw new OsintException(ex.Reason switch
            {
                WebFetchFailure.RobotsDisallowed => 403,
                WebFetchFailure.RateLimited => 429,
                WebFetchFailure.TooLarge => 413,
                WebFetchFailure.Timeout => 504,
                WebFetchFailure.Network or WebFetchFailure.HttpStatus => 502,
                _ => 400,
            }, ex.Message);
        }

        using var extractor = clients.CreateClient(nameof(OsintDocuments));
        using var body = new StringContent(Encoding.UTF8.GetString(page.Body), Encoding.UTF8, "text/html");
        using var request = new HttpRequestMessage(HttpMethod.Post, Endpoint(options.Value.ExtractorUrl!, "extract")) { Content = body };
        using var response = await SendAsync(extractor, request, ct);
        using var extracted = await ReadAsync(response, ct);
        var text = extracted.RootElement.GetProperty("text").GetString();
        if (string.IsNullOrWhiteSpace(text))
        {
            throw new OsintException(422, "The page contains no readable text.");
        }

        await PrepareAsync(ct);
        var final = new UriBuilder(page.FinalUri) { Fragment = "" }.Uri.AbsoluteUri;
        var id = new Guid(SHA256.HashData(Encoding.UTF8.GetBytes(accountId.ToString("N") + final)).AsSpan(0, 16));
        var document = new OsintDocument(id, final, text, time.GetUtcNow());
        using var stored = await IndexAsync(HttpMethod.Put, Collection + "/points?wait=true", new
        {
            points = new[] { new { id, vector = new { }, payload = new { owner = accountId, document.Url, document.Text, document.AddedAt } } },
        }, ct);
        return document;
    }

    public async Task<IReadOnlyList<OsintDocument>> SearchAsync(Guid accountId, string? query, CancellationToken ct)
    {
        if (query is { Length: > 200 })
        {
            throw new OsintException(400, "The search must use at most 200 characters.");
        }

        await PrepareAsync(ct);
        var filters = new List<object> { new { key = "owner", match = new { value = accountId } } };
        if (!string.IsNullOrWhiteSpace(query))
        {
            filters.Add(new { key = "text", match = new { text = query.Trim() } });
        }

        using var response = await IndexAsync(HttpMethod.Post, Collection + "/points/scroll",
            new { limit = 20, with_payload = true, filter = new { must = filters } }, ct);
        using var result = await ReadAsync(response, ct);
        return [.. result.RootElement.GetProperty("result").GetProperty("points").EnumerateArray().Select(point =>
        {
            var data = point.GetProperty("payload");
            return new OsintDocument(point.GetProperty("id").GetGuid(), data.GetProperty("url").GetString()!,
                data.GetProperty("text").GetString()!, data.GetProperty("addedAt").GetDateTimeOffset());
        })];
    }

    public async Task DeleteAsync(Guid accountId, Guid id, CancellationToken ct)
    {
        await PrepareAsync(ct);
        using var response = await IndexAsync(HttpMethod.Post, Collection + "/points/delete?wait=true", new
        {
            filter = new
            {
                must = new object[] { new { key = "owner", match = new { value = accountId } }, new { has_id = new[] { id } } },
            },
        }, ct);
    }

    public void Dispose() => _setup.Dispose();

    private async Task PrepareAsync(CancellationToken ct)
    {
        EnsureConfigured();
        await _setup.WaitAsync(ct);
        try
        {
            if (_ready)
            {
                return;
            }

            using var collection = await IndexAsync(HttpMethod.Get, Collection, null, ct, HttpStatusCode.NotFound);
            if (collection.StatusCode == HttpStatusCode.NotFound)
            {
                using var created = await IndexAsync(HttpMethod.Put, Collection, new { vectors = new { } }, ct);
            }

            using var index = await IndexAsync(HttpMethod.Put, Collection + "/index?wait=true", new
            {
                field_name = "text",
                field_schema = new { type = "text", tokenizer = "word", lowercase = true },
            }, ct);
            _ready = true;
        }
        finally
        {
            _setup.Release();
        }
    }

    private void EnsureConfigured()
    {
        if (string.IsNullOrWhiteSpace(options.Value.ExtractorUrl) || string.IsNullOrWhiteSpace(options.Value.IndexUrl)
            || string.IsNullOrWhiteSpace(options.Value.IndexKey))
        {
            throw new OsintException(503, "The document archive is unavailable.");
        }
    }

    private async Task<HttpResponseMessage> IndexAsync(HttpMethod method, string path, object? body, CancellationToken ct, HttpStatusCode? allowed = null)
    {
        using var client = clients.CreateClient(nameof(OsintDocuments));
        using var request = new HttpRequestMessage(method, Endpoint(options.Value.IndexUrl!, path));
        request.Headers.Add("api-key", options.Value.IndexKey);
        if (body is not null)
        {
            request.Content = JsonContent.Create(body, options: Json);
        }

        return await SendAsync(client, request, ct, allowed);
    }

    private static Uri Endpoint(string host, string path) => new(new Uri(host.TrimEnd('/') + "/"), path);

    private static async Task<HttpResponseMessage> SendAsync(HttpClient client, HttpRequestMessage request, CancellationToken ct, HttpStatusCode? allowed = null)
    {
        try
        {
            var response = await client.SendAsync(request, ct);
            if (response.IsSuccessStatusCode || response.StatusCode == allowed)
            {
                return response;
            }

            var status = (int)response.StatusCode;
            response.Dispose();
            throw new OsintException(502, string.Create(CultureInfo.InvariantCulture, $"The document backend returned HTTP {status}."));
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException && !ct.IsCancellationRequested)
        {
            throw new OsintException(503, "The document backend is unreachable.");
        }
    }

    private static async Task<JsonDocument> ReadAsync(HttpResponseMessage response, CancellationToken ct) =>
        await response.Content.ReadFromJsonAsync<JsonDocument>(cancellationToken: ct)
            ?? throw new OsintException(502, "The document backend returned an empty response.");
}

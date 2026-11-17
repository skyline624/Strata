using System.Globalization;
using System.Net;
using System.Text.Json;

namespace ServeurIa.Modules.Osint;

/// <summary>A SpiderFoot module, from <c>/static/modules-meta.json</c> (written when the image is built, see <c>deploy/osint</c>).</summary>
public sealed record SpiderFootModule(string Name, string Description, IReadOnlyList<string> Groups, IReadOnlyList<string> Flags, IReadOnlyList<string> Categories)
{
    public bool NeedsKey => Flags.Contains("apikey", StringComparer.OrdinalIgnoreCase);

    /// <summary>Touches the target or runs a tool: not for a passive scan.</summary>
    public bool Invasive => Flags.Contains("invasive", StringComparer.OrdinalIgnoreCase);

    public bool Slow => Flags.Contains("slow", StringComparer.OrdinalIgnoreCase);

    /// <summary>Needs something this image does not have (an external tool, Tor).</summary>
    public bool Unavailable => Flags.Contains("tool", StringComparer.OrdinalIgnoreCase) || Flags.Contains("tor", StringComparer.OrdinalIgnoreCase);

    /// <summary>Safe to run in a passive scan: SpiderFoot's own "passive" use case, minus what is invasive.</summary>
    public bool Passive => Groups.Contains("passive", StringComparer.OrdinalIgnoreCase) && !Invasive && !Unavailable;
}

/// <summary>What <c>/scanstatus</c> says. <see cref="Status"/> is STARTING, RUNNING, ABORT-REQUESTED, ABORTED, FINISHED or ERROR-FAILED.</summary>
public sealed record SpiderFootStatus(string Status)
{
    public bool Ended => Status is "FINISHED" or "ABORTED" or "ERROR-FAILED";
}

public sealed record SpiderFootEvent(DateTimeOffset At, string Data, string Source, string Module, int Confidence, int Risk, string Type);

/// <summary>
/// Drives SpiderFoot through its JSON endpoints. The scan endpoints (<c>/startscan</c>, <c>/stopscan</c>, <c>/scandelete</c>, <c>/scanstatus</c>,
/// <c>/scaneventresults</c>) take no CSRF token in 4.0.0 (only the settings pages do), so no shim is needed inside the image.
/// </summary>
public sealed class SpiderFootClient(IHttpClientFactory http)
{
    public const string HttpClientName = "osint-spiderfoot";

    private HttpClient Client() => http.CreateClient(HttpClientName);

    public bool Configured => Client().BaseAddress is not null;

    public async Task<IReadOnlyList<SpiderFootModule>> ModulesAsync(CancellationToken ct)
    {
        var rows = await GetJsonAsync("static/modules-meta.json", ct);
        if (rows.ValueKind != JsonValueKind.Array)
        {
            throw new OsintException(502, "SpiderFoot did not return its module list: the image lacks modules-meta.json (rebuild it from deploy/osint).");
        }

        return [.. rows.EnumerateArray().Select(m => new SpiderFootModule(
            m.GetProperty("name").GetString() ?? "",
            m.TryGetProperty("descr", out var d) ? d.GetString() ?? "" : "",
            Strings(m, "groups"),
            Strings(m, "flags"),
            Strings(m, "cats")))];
    }

    /// <summary>Starts a scan with exactly these modules; returns SpiderFoot's id of the scan.</summary>
    public async Task<string> StartAsync(string name, string target, IReadOnlyList<string> modules, CancellationToken ct)
    {
        using var request = new HttpRequestMessage(HttpMethod.Post, "startscan")
        {
            Content = new FormUrlEncodedContent(new Dictionary<string, string>
            {
                ["scanname"] = name,
                ["scantarget"] = target,
                ["modulelist"] = string.Join(',', modules),
                ["typelist"] = "",
                ["usecase"] = "",
            }),
        };
        request.Headers.Accept.ParseAdd("application/json");
        var reply = await SendAsync(request, ct);
        return reply.ValueKind == JsonValueKind.Array && reply.GetArrayLength() == 2 && reply[0].GetString() == "SUCCESS"
            ? reply[1].GetString() ?? throw Down("SpiderFoot returned no scan id.")
            : throw new OsintException(502, "SpiderFoot refused the scan: " + (reply.ValueKind == JsonValueKind.Array && reply.GetArrayLength() == 2 ? reply[1].ToString() : reply.ToString()));
    }

    /// <summary>Null when SpiderFoot does not know the scan.</summary>
    public async Task<SpiderFootStatus?> StatusAsync(string id, CancellationToken ct)
    {
        var reply = await GetJsonAsync("scanstatus?id=" + Uri.EscapeDataString(id), ct);
        return reply.ValueKind == JsonValueKind.Array && reply.GetArrayLength() >= 6 ? new SpiderFootStatus(reply[5].GetString() ?? "") : null;
    }

    public async Task<IReadOnlyList<SpiderFootEvent>> EventsAsync(string id, CancellationToken ct)
    {
        var reply = await GetJsonAsync("scaneventresults?id=" + Uri.EscapeDataString(id) + "&eventType=ALL", ct);
        if (reply.ValueKind != JsonValueKind.Array)
        {
            return [];
        }

        // Row: [seen, data, source data, module, confidence, visibility, risk, hash, false positive, parent false positive, type]. Text is HTML-escaped.
        return [.. reply.EnumerateArray().Where(r => r.ValueKind == JsonValueKind.Array && r.GetArrayLength() >= 11).Select(r => new SpiderFootEvent(
            DateTimeOffset.TryParse(r[0].GetString(), CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal, out var at) ? at : DateTimeOffset.UtcNow,
            WebUtility.HtmlDecode(r[1].GetString() ?? ""),
            WebUtility.HtmlDecode(r[2].GetString() ?? ""),
            r[3].GetString() ?? "",
            r[4].TryGetInt32(out var confidence) ? confidence : 0,
            r[6].TryGetInt32(out var risk) ? risk : 0,
            r[10].GetString() ?? ""))];
    }

    public async Task StopAsync(string id, CancellationToken ct) => await GetAsync("stopscan?id=" + Uri.EscapeDataString(id), ct);

    public async Task DeleteAsync(string id, CancellationToken ct) => await GetAsync("scandelete?id=" + Uri.EscapeDataString(id), ct);

    private static string[] Strings(JsonElement row, string name) =>
        row.TryGetProperty(name, out var list) && list.ValueKind == JsonValueKind.Array ? [.. list.EnumerateArray().Select(x => x.GetString() ?? "")] : [];

    private static OsintException Down(string message) => new(502, message);

    private async Task<JsonElement> GetJsonAsync(string path, CancellationToken ct)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, path);
        request.Headers.Accept.ParseAdd("application/json");
        return await SendAsync(request, ct);
    }

    private async Task GetAsync(string path, CancellationToken ct)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, path);
        await SendAsync(request, ct);
    }

    private async Task<JsonElement> SendAsync(HttpRequestMessage request, CancellationToken ct)
    {
        var client = Client();
        if (client.BaseAddress is null)
        {
            throw new OsintException(503, "SpiderFoot is not configured (Osint:SpiderFootUrl).");
        }

        try
        {
            using var response = await client.SendAsync(request, ct);
            if (!response.IsSuccessStatusCode)
            {
                throw Down($"SpiderFoot answered {(int)response.StatusCode}.");
            }

            var text = await response.Content.ReadAsStringAsync(ct);
            return string.IsNullOrWhiteSpace(text) ? default : JsonDocument.Parse(text).RootElement.Clone();
        }
        catch (HttpRequestException ex)
        {
            throw Down("SpiderFoot is unreachable: " + ex.Message);
        }
        catch (TaskCanceledException) when (!ct.IsCancellationRequested)
        {
            throw Down("SpiderFoot did not answer in time.");
        }
        catch (JsonException)
        {
            throw Down("SpiderFoot returned something that is not JSON.");
        }
    }
}

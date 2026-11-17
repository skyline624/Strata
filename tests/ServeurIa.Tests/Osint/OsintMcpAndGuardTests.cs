using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using ModelContextProtocol;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;
using ServeurIa.Modules.Osint;
using ServeurIa.Modules.Osint.Domain;
using ServeurIa.Tests.Brain;

namespace ServeurIa.Tests.Osint;

/// <summary>The target rules, without a brain.</summary>
public sealed class TargetGuardTests
{
    [Theory]
    [InlineData(OsintTargetKind.Domain, "  WWW.Example.org. ", "www.example.org")]
    [InlineData(OsintTargetKind.Domain, "bücher.de", "xn--bcher-kva.de")]
    [InlineData(OsintTargetKind.Email, "Jane.Doe@Example.ORG", "jane.doe@example.org")]
    [InlineData(OsintTargetKind.PersonName, "  Jane   Doe ", "Jane Doe")]
    [InlineData(OsintTargetKind.PersonName, "Zoë O'Brien-Smith", "Zoë O'Brien-Smith")]
    [InlineData(OsintTargetKind.Username, "jane_doe-42", "jane_doe-42")]
    [InlineData(OsintTargetKind.Phone, "+33612345678", "+33612345678")]
    [InlineData(OsintTargetKind.Asn, "15169", "15169")]
    [InlineData(OsintTargetKind.Netblock, "2606:4700::/48", "2606:4700::/48")]
    public void AValidTargetIsNormalised(OsintTargetKind kind, string raw, string expected) =>
        Assert.Equal(expected, TargetGuard.Normalize(kind, raw, OsintMode.Passive));

    [Theory]
    [InlineData(OsintTargetKind.Domain, "")]
    [InlineData(OsintTargetKind.Domain, "-bad.example.org")]
    [InlineData(OsintTargetKind.Domain, "example.123")]
    [InlineData(OsintTargetKind.Domain, "example.org/path")]
    [InlineData(OsintTargetKind.Domain, "router.home.arpa")]
    [InlineData(OsintTargetKind.Email, "jane@localhost")]
    [InlineData(OsintTargetKind.Email, "jane@nas.lan")]
    [InlineData(OsintTargetKind.Email, "@example.org")]
    [InlineData(OsintTargetKind.PersonName, "Jane")]
    [InlineData(OsintTargetKind.PersonName, "Jane \"The Snake\" Doe")]
    [InlineData(OsintTargetKind.Username, "a")]
    [InlineData(OsintTargetKind.Username, "bad name")]
    [InlineData(OsintTargetKind.Phone, "0612345678")]
    [InlineData(OsintTargetKind.Asn, "0")]
    [InlineData(OsintTargetKind.Asn, "4200000001")]
    [InlineData(OsintTargetKind.Ip, "999.1.1.1")]
    [InlineData(OsintTargetKind.Ip, "fe80::1%eth0")]
    [InlineData(OsintTargetKind.Ip, "64:ff9b::a00:1")]
    [InlineData(OsintTargetKind.Netblock, "93.184.216.0/33")]
    [InlineData(OsintTargetKind.Netblock, "2606:4700::/32")]
    public void AnInvalidOrNonPublicTargetIsRefused(OsintTargetKind kind, string raw) =>
        Assert.Equal(400, Assert.Throws<OsintException>(() => TargetGuard.Normalize(kind, raw, OsintMode.Passive)).Status);

    [Fact]
    public void ABlockIsSmallerForAnActiveScan()
    {
        Assert.Equal("93.184.216.0/22", TargetGuard.Normalize(OsintTargetKind.Netblock, "93.184.216.0/22", OsintMode.Passive));
        Assert.Equal(400, Assert.Throws<OsintException>(() => TargetGuard.Normalize(OsintTargetKind.Netblock, "93.184.216.0/22", OsintMode.Active)).Status);
    }

    [Theory]
    [InlineData("8.8.8.8", true)]
    [InlineData("1.1.1.1", true)]
    [InlineData("2606:4700:4700::1111", true)]
    [InlineData("0.0.0.0", false)]
    [InlineData("255.255.255.255", false)]
    [InlineData("224.0.0.1", false)]
    [InlineData("172.31.255.255", false)]
    [InlineData("172.32.0.1", true)]
    [InlineData("100.127.255.255", false)]
    [InlineData("::", false)]
    [InlineData("2001:db8::1", false)]
    [InlineData("::ffff:127.0.0.1", false)]
    public void PublicAddressesAreTellApartFromTheRest(string address, bool isPublic) =>
        Assert.Equal(isPublic, TargetGuard.IsPublic(IPAddress.Parse(address)));

    [Fact]
    public void ASpiderFootTargetQuotesNamesAndUsernames()
    {
        Assert.Equal("\"Jane Doe\"", TargetGuard.SpiderFootTarget(OsintTargetKind.PersonName, "Jane Doe"));
        Assert.Equal("\"jane\"", TargetGuard.SpiderFootTarget(OsintTargetKind.Username, "jane"));
        Assert.Equal("example.org", TargetGuard.SpiderFootTarget(OsintTargetKind.Domain, "example.org"));
    }
}

/// <summary>The OSINT MCP tools through the official client: same service, same guardrails.</summary>
public sealed class OsintMcpTests : IDisposable
{
    private readonly OsintBrain _brain = new();

    private HttpClient? _admin;

    public void Dispose()
    {
        _admin?.Dispose();
        _brain.Dispose();
    }

    private async Task<McpClient> ConnectAsync(string key)
    {
        var http = _brain.Factory.CreateClient(new() { HandleCookies = false, AllowAutoRedirect = false });
        http.DefaultRequestHeaders.Authorization = new("Bearer", key);
        return await McpClient.CreateAsync(new HttpClientTransport(
            new HttpClientTransportOptions { Endpoint = new Uri("http://localhost/mcp"), TransportMode = HttpTransportMode.StreamableHttp },
            http,
            ownsHttpClient: true));
    }

    private async Task<string> KeyAsync(params string[] scopes)
    {
        _admin ??= await _brain.AdminAsync();
        return await _brain.Factory.CreateKeyAsync(_admin, scopes);
    }

    private static JsonElement Structured(CallToolResult result) => result.StructuredContent ?? throw new InvalidOperationException("no structured content");

    private static Dictionary<string, object?> Args(params (string, object?)[] pairs) => pairs.ToDictionary(p => p.Item1, p => p.Item2);

    [Fact]
    public async Task TheToolsAreListedOnlyForAKeyWithTheOsintScope()
    {
        await using var osint = await ConnectAsync(await KeyAsync("mcp", "osint"));
        await using var llm = await ConnectAsync(await KeyAsync("mcp", "llm"));

        Assert.Equal(
            ["osint_delete_scan", "osint_list_modules", "osint_list_scans", "osint_scan_results", "osint_scan_status", "osint_start_scan"],
            (await osint.ListToolsAsync()).Select(t => t.Name).Where(n => n.StartsWith("osint_", StringComparison.Ordinal)).Order());
        Assert.DoesNotContain(await llm.ListToolsAsync(), t => t.Name.StartsWith("osint_", StringComparison.Ordinal));
        var start = (await osint.ListToolsAsync()).Single(t => t.Name == "osint_start_scan");
        Assert.Equal(["target", "kind", "purpose"], start.JsonSchema.GetProperty("required").EnumerateArray().Select(r => r.GetString()));
    }

    [Fact]
    public async Task AScanRunsThroughTheTools()
    {
        await using var client = await ConnectAsync(await KeyAsync("mcp", "osint"));

        var started = Structured(await client.CallToolAsync("osint_start_scan", Args(("target", "example.org"), ("kind", "domain"), ("purpose", "Check the exposure of my own domain"))));
        var id = started.GetProperty("id").GetGuid();
        Assert.Equal("Running", started.GetProperty("state").GetString());
        _brain.SpiderFoot.Finish(_brain.SpiderFoot.LastId, rows: [FakeSpiderFoot.Row("INTERNET_NAME", "www.example.org"), FakeSpiderFoot.Row("RAW_RIR_DATA", new string('x', 2000))]);
        Assert.True(await BrainFactory.WaitUntil(async () => Structured(await client.CallToolAsync("osint_scan_status", Args(("scan_id", id)))).GetProperty("state").GetString() == "Finished"));

        var results = Structured(await client.CallToolAsync("osint_scan_results", Args(("scan_id", id), ("limit", 10))));
        Assert.Equal(2, results.GetProperty("total").GetInt32());
        Assert.Equal(503, results.GetProperty("items").EnumerateArray().Max(i => i.GetProperty("data").GetString()!.Length));
        Assert.Single(Structured(await client.CallToolAsync("osint_list_scans", Args(("state", "Finished")))).GetProperty("scans").EnumerateArray());
        Assert.Equal(6, Structured(await client.CallToolAsync("osint_list_modules", Args())).GetProperty("modules").GetArrayLength());

        Assert.True(Structured(await client.CallToolAsync("osint_delete_scan", Args(("scan_id", id)))).GetProperty("deleted").GetBoolean());
        Assert.Contains("not found", await RefusalAsync(client, "osint_scan_status", Args(("scan_id", id))), StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task TheToolsApplyTheSameGuardrails()
    {
        await using var client = await ConnectAsync(await KeyAsync("mcp", "osint"));

        Assert.Contains("purpose is required", await RefusalAsync(client, "osint_start_scan", Args(("target", "example.org"), ("kind", "domain"), ("purpose", ""))), StringComparison.Ordinal);
        Assert.Contains("not a valid target", await RefusalAsync(client, "osint_start_scan", Args(("target", "192.168.1.1"), ("kind", "ip"), ("purpose", "Check my own router"))), StringComparison.Ordinal);
        Assert.Contains("acknowledged", await RefusalAsync(client, "osint_start_scan", Args(("target", "Jane Doe"), ("kind", "personName"), ("purpose", "Check my own exposure"))), StringComparison.Ordinal);
        Assert.Empty(_brain.SpiderFoot.Started);

        // The key belongs to an administrator account: with the acknowledgement, a passive scan of a person starts.
        var person = Structured(await client.CallToolAsync("osint_start_scan", Args(("target", "Jane Doe"), ("kind", "personName"), ("purpose", "Check my own exposure"), ("acknowledged", true))));
        Assert.True(person.GetProperty("naturalPerson").GetBoolean());
        Assert.Equal("\"Jane Doe\"", _brain.SpiderFoot.Started.Single().Target);
    }

    private static async Task<string> RefusalAsync(McpClient client, string tool, Dictionary<string, object?> args)
    {
        try
        {
            var result = await client.CallToolAsync(tool, args);
            Assert.True(result.IsError, $"{tool} was not refused");
            return string.Concat(result.Content.OfType<TextContentBlock>().Select(b => b.Text));
        }
        catch (McpException e)
        {
            return e.Message;
        }
    }
}

using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Data.Sqlite;
using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Access;
using ServeurIa.Modules.Osint;
using ServeurIa.Modules.Osint.Domain;
using ServeurIa.Tests.Brain;

namespace ServeurIa.Tests.Osint;

/// <summary>The OSINT API and its guardrails on the whole brain, with a fake SpiderFoot over HTTP.</summary>
public sealed class OsintApiTests : IDisposable
{
    private readonly OsintBrain _brain = new();

    public void Dispose() => _brain.Dispose();

    private static string[] Strings(JsonElement list) => [.. list.EnumerateArray().Select(x => x.GetString()!)];

    [Fact]
    public async Task TheModuleIsOffUntilAnAdminTurnsItOn()
    {
        using var admin = await _brain.AdminAsync(enable: false);

        var refused = await admin.PostAsJsonAsync("/api/osint/scans", OsintBrain.Body());
        Assert.Equal(HttpStatusCode.Forbidden, refused.StatusCode);
        Assert.Empty(_brain.SpiderFoot.Started);
        Assert.False((await admin.GetFromJsonAsync<JsonElement>("/api/osint/settings")).GetProperty("enabled").GetBoolean());

        await OsintBrain.SetAsync(admin, new { enabled = true });
        var scan = await OsintBrain.StartAsync(admin, OsintBrain.Body());
        Assert.Equal("Running", scan.GetProperty("state").GetString());
    }

    [Fact]
    public async Task AccessIsNeverImplicit()
    {
        using var admin = await _brain.AdminAsync();
        await _brain.Factory.CreateAccountAsync(admin, "alice");
        using var alice = await _brain.Factory.LoginAsync("alice");
        using var llmKey = _brain.Factory.KeyClient(await _brain.Factory.CreateKeyAsync(admin, "llm", "mcp"));
        using var adminKeyWithoutScope = _brain.Factory.KeyClient(await _brain.Factory.CreateKeyAsync(admin, "admin"));
        using var osintKey = _brain.Factory.KeyClient(await _brain.Factory.CreateKeyAsync(admin, "osint"));

        // A console user that is not an admin, and keys without the scope (an admin key included), are refused.
        Assert.Equal(HttpStatusCode.Forbidden, (await alice.GetAsync("/api/osint/scans")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await llmKey.GetAsync("/api/osint/scans")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await adminKeyWithoutScope.GetAsync("/api/osint/scans")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await osintKey.GetAsync("/api/osint/scans")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await admin.GetAsync("/api/osint/scans")).StatusCode);
        // The admin routes need the admin scope too.
        Assert.Equal(HttpStatusCode.Forbidden, (await osintKey.GetAsync("/api/osint/audit")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await osintKey.GetAsync("/api/osint/settings")).StatusCode);

        // A user cannot give herself an osint key.
        var key = await alice.PostAsJsonAsync("/api/keys", new { name = "mine", scopes = new[] { "osint" } });
        Assert.Equal(HttpStatusCode.BadRequest, key.StatusCode);
    }

    [Fact]
    public async Task APurposeIsRequiredAndTheRefusalIsAudited()
    {
        using var admin = await _brain.AdminAsync();

        foreach (var purpose in new[] { "", "   ", "because", new string('x', TargetGuard.MaxPurposeLength + 1) })
        {
            await OsintBrain.StartAsync(admin, OsintBrain.Body(purpose: purpose), HttpStatusCode.BadRequest);
        }

        Assert.Empty(_brain.SpiderFoot.Started);
        var refused = await _brain.AuditAsync(admin, "scan.refused");
        Assert.Equal(4, refused.Length);
        Assert.Equal("example.org", refused[0].GetProperty("target").GetString());
        Assert.Contains("purpose is required", refused[0].GetProperty("detail").GetString(), StringComparison.Ordinal);
        Assert.Equal("admin", refused[0].GetProperty("accountName").GetString());
    }

    [Theory]
    [InlineData("ip", "10.1.2.3")]
    [InlineData("ip", "127.0.0.1")]
    [InlineData("ip", "192.168.1.10")]
    [InlineData("ip", "172.16.0.1")]
    [InlineData("ip", "169.254.169.254")]
    [InlineData("ip", "100.64.0.1")]
    [InlineData("ip", "::1")]
    [InlineData("ip", "fe80::1")]
    [InlineData("ip", "fd00::1")]
    [InlineData("ip", "::ffff:10.0.0.1")]
    [InlineData("netblock", "10.0.0.0/24")]
    [InlineData("netblock", "192.168.0.0/16")]
    [InlineData("netblock", "198.51.96.0/20")]
    [InlineData("netblock", "8.0.0.0/8")]
    [InlineData("domain", "localhost")]
    [InlineData("domain", "printer")]
    [InlineData("domain", "nas.local")]
    [InlineData("domain", "db.internal")]
    [InlineData("domain", "10.0.0.1")]
    [InlineData("domain", "hidden.onion")]
    [InlineData("asn", "AS64512")]
    public async Task APrivateReservedOrInternalTargetIsRefused(string kind, string target)
    {
        using var admin = await _brain.AdminAsync();

        await OsintBrain.StartAsync(admin, OsintBrain.Body(target, kind), HttpStatusCode.BadRequest);

        Assert.Empty(_brain.SpiderFoot.Started);
        Assert.Single(await _brain.AuditAsync(admin, "scan.refused"));
    }

    [Theory]
    [InlineData("ip", "93.184.216.34", "93.184.216.34")]
    [InlineData("ip", "2606:2800:220:1:248:1893:25c8:1946", "2606:2800:220:1:248:1893:25c8:1946")]
    [InlineData("domain", "Example.COM.", "example.com")]
    [InlineData("netblock", "203.0.114.0/24", "203.0.114.0/24")]
    [InlineData("asn", "AS15169", "15169")]
    public async Task APublicTargetIsAcceptedAndHandedToSpiderFootNormalised(string kind, string target, string expected)
    {
        using var admin = await _brain.AdminAsync();

        var scan = await OsintBrain.StartAsync(admin, OsintBrain.Body(target, kind));

        Assert.Equal(expected, scan.GetProperty("target").GetString());
        Assert.Equal(expected, _brain.SpiderFoot.Started.Single().Target);
    }

    [Fact]
    public async Task AnActiveScanRefusesADomainThatResolvesToTheInternalNetwork()
    {
        using var admin = await _brain.AdminAsync();
        _brain.Resolver.Answers["corp.example.org"] = [System.Net.IPAddress.Parse("10.0.0.7")];
        _brain.Resolver.Answers["www.example.org"] = [System.Net.IPAddress.Parse("93.184.216.34")];

        await OsintBrain.StartAsync(admin, OsintBrain.Body("corp.example.org", extra: [("mode", "active")]), HttpStatusCode.BadRequest);
        var ok = await OsintBrain.StartAsync(admin, OsintBrain.Body("www.example.org", extra: [("mode", "active")]));

        Assert.Equal("Active", ok.GetProperty("mode").GetString());
        Assert.Contains("sfp_portscan_tcp", _brain.SpiderFoot.Started.Single().Modules);
    }

    [Fact]
    public async Task PassiveIsTheDefaultAndNeverRunsInvasiveToolOrKeyModules()
    {
        using var admin = await _brain.AdminAsync();

        var scan = await OsintBrain.StartAsync(admin, OsintBrain.Body());

        Assert.Equal("Passive", scan.GetProperty("mode").GetString());
        Assert.Equal(["sfp_accounts", "sfp_crt", "sfp_dnsresolve"], Strings(scan.GetProperty("modules")).Order());
        Assert.Equal(["sfp_accounts", "sfp_crt", "sfp_dnsresolve"], _brain.SpiderFoot.Started.Single().Modules.Order());

        // A module that the mode does not allow cannot be asked for.
        await OsintBrain.StartAsync(admin, OsintBrain.Body(extra: [("modules", new[] { "sfp_portscan_tcp" })]), HttpStatusCode.BadRequest);
        await OsintBrain.StartAsync(admin, OsintBrain.Body(extra: [("modules", new[] { "sfp_shodan" })]), HttpStatusCode.BadRequest);
        var narrowed = await OsintBrain.StartAsync(admin, OsintBrain.Body(extra: [("modules", new[] { "sfp_crt" })]));
        Assert.Equal(["sfp_crt"], Strings(narrowed.GetProperty("modules")));

        var modules = await admin.GetFromJsonAsync<JsonElement>("/api/osint/modules");
        Assert.Equal(6, modules.GetArrayLength());
        Assert.True(modules.EnumerateArray().Single(m => m.GetProperty("name").GetString() == "sfp_shodan").GetProperty("needsKey").GetBoolean());
        Assert.False(modules.EnumerateArray().Single(m => m.GetProperty("name").GetString() == "sfp_portscan_tcp").GetProperty("passive").GetBoolean());
    }

    [Fact]
    public async Task OnlyAnAdminMayRunAnActiveScanOrTargetAPerson()
    {
        using var admin = await _brain.AdminAsync();
        var userId = await _brain.Factory.CreateAccountAsync(admin, "alice");
        var user = new OsintCaller(userId, AccountRole.User);

        var active = await Assert.ThrowsAsync<OsintException>(() => _brain.Service.StartAsync(user, new StartScanBody("example.org", "domain", "Check my own domain", "active"), default));
        var person = await Assert.ThrowsAsync<OsintException>(() => _brain.Service.StartAsync(user, new StartScanBody("jane@example.org", "email", "Check my own address", Acknowledged: true), default));
        var plain = await _brain.Service.StartAsync(user, new StartScanBody("example.org", "domain", "Check my own domain"), default);

        Assert.Equal(403, active.Status);
        Assert.Equal(403, person.Status);
        Assert.Equal(OsintScanState.Running, plain.State);
        Assert.Single(_brain.SpiderFoot.Started);
        Assert.Equal(2, (await _brain.AuditAsync(admin, "scan.refused")).Length);
    }

    [Theory]
    [InlineData("jane@example.org", "email", "jane@example.org")]
    [InlineData("Jane Doe", "personName", "\"Jane Doe\"")]
    [InlineData("janedoe42", "username", "\"janedoe42\"")]
    [InlineData("+33612345678", "phone", "+33612345678")]
    public async Task APersonNeedsAnAcknowledgementAndAPassiveScan(string target, string kind, string spiderFootTarget)
    {
        using var admin = await _brain.AdminAsync();

        // No acknowledgement, a false one, or an active scan: refused.
        await OsintBrain.StartAsync(admin, OsintBrain.Body(target, kind), HttpStatusCode.BadRequest);
        await OsintBrain.StartAsync(admin, OsintBrain.Body(target, kind, extra: [("acknowledged", false)]), HttpStatusCode.BadRequest);
        await OsintBrain.StartAsync(admin, OsintBrain.Body(target, kind, extra: [("acknowledged", true), ("mode", "active")]), HttpStatusCode.BadRequest);
        Assert.Empty(_brain.SpiderFoot.Started);

        var scan = await OsintBrain.StartAsync(admin, OsintBrain.Body(target, kind, extra: [("acknowledged", true)]));

        Assert.True(scan.GetProperty("naturalPerson").GetBoolean());
        Assert.NotEqual(JsonValueKind.Null, scan.GetProperty("acknowledgedAt").ValueKind);
        Assert.Equal("Passive", scan.GetProperty("mode").GetString());
        Assert.Equal(spiderFootTarget, _brain.SpiderFoot.Started.Single().Target);
        var started = (await _brain.AuditAsync(admin, "scan.start")).Single();
        Assert.Contains("natural person, acknowledged", started.GetProperty("detail").GetString(), StringComparison.Ordinal);
        Assert.Equal(3, (await _brain.AuditAsync(admin, "scan.refused")).Length);
    }

    [Fact]
    public async Task EveryActionIsAuditedAndTheAuditCannotBeChanged()
    {
        using var admin = await _brain.AdminAsync();
        var scan = await OsintBrain.StartAsync(admin, OsintBrain.Body());
        var id = scan.GetProperty("id").GetGuid();
        _brain.SpiderFoot.Finish(_brain.SpiderFoot.LastId, rows: OsintBrainRows.One());
        await OsintBrain.WaitAsync(admin, id, "Finished");
        (await admin.GetAsync($"/api/osint/scans/{id}/results")).EnsureSuccessStatusCode();
        (await admin.GetAsync($"/api/osint/scans/{id}/export?format=csv")).EnsureSuccessStatusCode();
        (await admin.DeleteAsync($"/api/osint/scans/{id}")).EnsureSuccessStatusCode();

        var actions = (await _brain.AuditAsync(admin)).Select(a => a.GetProperty("action").GetString()).ToArray();
        foreach (var expected in new[] { "settings.update", "scan.start", "scan.finished", "results.read", "results.export", "scan.delete" })
        {
            Assert.Contains(expected, actions);
        }

        var start = (await _brain.AuditAsync(admin, "scan.start")).Single();
        Assert.Equal("example.org", start.GetProperty("target").GetString());
        Assert.Equal("Check the exposure of my own domain", start.GetProperty("purpose").GetString());
        Assert.Equal(id, start.GetProperty("scanId").GetGuid());

        // No route changes or deletes an entry...
        var entry = start.GetProperty("id").GetGuid();
        Assert.True((await admin.DeleteAsync($"/api/osint/audit/{entry}")).StatusCode is HttpStatusCode.NotFound or HttpStatusCode.MethodNotAllowed);
        Assert.True((await admin.PutAsJsonAsync($"/api/osint/audit/{entry}", new { action = "x" })).StatusCode is HttpStatusCode.NotFound or HttpStatusCode.MethodNotAllowed);

        // ...and the database refuses even a direct statement. The entry outlived its scan.
        var update = await Assert.ThrowsAnyAsync<SqliteException>(() => _brain.SqlAsync(db => db.Database.ExecuteSqlRawAsync("UPDATE osint_Audit SET Purpose = 'x'")));
        var delete = await Assert.ThrowsAnyAsync<SqliteException>(() => _brain.SqlAsync(db => db.Database.ExecuteSqlRawAsync("DELETE FROM osint_Audit")));
        Assert.Contains("append-only", update.Message, StringComparison.Ordinal);
        Assert.Contains("append-only", delete.Message, StringComparison.Ordinal);
        Assert.Single(await _brain.AuditAsync(admin, "scan.start"));
    }

    [Fact]
    public async Task ScansPerDayAreLimitedPerAccount()
    {
        using var admin = await _brain.AdminAsync();
        await OsintBrain.SetAsync(admin, new { scansPerDay = 2 });

        await OsintBrain.StartAsync(admin, OsintBrain.Body());
        await OsintBrain.StartAsync(admin, OsintBrain.Body());
        var third = await admin.PostAsJsonAsync("/api/osint/scans", OsintBrain.Body());

        Assert.Equal(HttpStatusCode.TooManyRequests, third.StatusCode);
        Assert.Equal(2, _brain.SpiderFoot.Started.Count);
        Assert.Contains("per 24 hours", (await BrainFactory.Json(third)).GetProperty("title").GetString(), StringComparison.Ordinal);

        // The limit is counted on the audit: deleting scans does not give the quota back.
        foreach (var s in (await admin.GetFromJsonAsync<JsonElement>("/api/osint/scans")).EnumerateArray().ToArray())
        {
            await admin.DeleteAsync($"/api/osint/scans/{s.GetProperty("id").GetGuid()}");
        }

        Assert.Equal(HttpStatusCode.TooManyRequests, (await admin.PostAsJsonAsync("/api/osint/scans", OsintBrain.Body())).StatusCode);
    }

    [Fact]
    public async Task ConcurrentScansAreLimited()
    {
        using var admin = await _brain.AdminAsync();
        await OsintBrain.SetAsync(admin, new { maxConcurrentScans = 1 });

        var first = await OsintBrain.StartAsync(admin, OsintBrain.Body());
        Assert.Equal(HttpStatusCode.TooManyRequests, (await admin.PostAsJsonAsync("/api/osint/scans", OsintBrain.Body("example.net"))).StatusCode);

        _brain.SpiderFoot.Finish(_brain.SpiderFoot.LastId);
        await OsintBrain.WaitAsync(admin, first.GetProperty("id").GetGuid(), "Finished");
        await OsintBrain.StartAsync(admin, OsintBrain.Body("example.net"));
    }

    [Fact]
    public async Task TheFindingsAreImportedCleanedAndSpiderFootForgetsTheScan()
    {
        using var admin = await _brain.AdminAsync();
        var scan = await OsintBrain.StartAsync(admin, OsintBrain.Body());
        var id = scan.GetProperty("id").GetGuid();
        var sf = _brain.SpiderFoot.LastId;
        _brain.SpiderFoot.Finish(
            sf,
            rows:
            [
                FakeSpiderFoot.Row("INTERNET_NAME", "www.example.org"),
                FakeSpiderFoot.Row("INTERNET_NAME", "www.example.org"), // same type, data and module: kept once
                FakeSpiderFoot.Row("INTERNET_NAME", "api.example.org", "sfp_crt"),
                FakeSpiderFoot.Row("ROOT", "example.org"),
                FakeSpiderFoot.Row("EMAILADDR", "a&amp;b@example.org", source: "&lt;b&gt;"),
                FakeSpiderFoot.Row("PASSWORD_COMPROMISED", "hunter2", "sfp_haveibeenpwned"),
                FakeSpiderFoot.Row("TCP_PORT_OPEN", "=HYPERLINK(\"http://evil\")", risk: 50),
            ]);

        var done = await OsintBrain.WaitAsync(admin, id, "Finished");

        Assert.Equal(5, done.GetProperty("findingCount").GetInt32());
        Assert.Equal(2, done.GetProperty("summary").GetProperty("INTERNET_NAME").GetInt32());
        Assert.Contains(sf, _brain.SpiderFoot.Deleted);
        Assert.NotEqual(JsonValueKind.Null, done.GetProperty("endedAt").ValueKind);

        var results = await admin.GetFromJsonAsync<JsonElement>($"/api/osint/scans/{id}/results?limit=100");
        var items = results.GetProperty("items").EnumerateArray().ToArray();
        Assert.Equal(5, results.GetProperty("total").GetInt32());
        Assert.Contains(items, i => i.GetProperty("data").GetString() == "a&b@example.org" && i.GetProperty("source").GetString() == "<b>");
        var secret = items.Single(i => i.GetProperty("type").GetString() == "PASSWORD_COMPROMISED");
        Assert.Equal("[redacted]", secret.GetProperty("data").GetString());
        Assert.DoesNotContain("hunter2", await (await admin.GetAsync($"/api/osint/scans/{id}/export?format=json")).Content.ReadAsStringAsync(), StringComparison.Ordinal);

        var page = await admin.GetFromJsonAsync<JsonElement>($"/api/osint/scans/{id}/results?type=INTERNET_NAME&limit=1&offset=1");
        Assert.Equal(2, page.GetProperty("total").GetInt32());
        Assert.Single(page.GetProperty("items").EnumerateArray());

        var csv = await (await admin.GetAsync($"/api/osint/scans/{id}/export?format=csv")).Content.ReadAsStringAsync();
        Assert.StartsWith("type,data,source,module,confidence,risk,firstSeen\r\n", csv, StringComparison.Ordinal);
        Assert.Contains("'=HYPERLINK(\"\"http://evil\"\")", csv, StringComparison.Ordinal);
        var export = await admin.GetFromJsonAsync<JsonElement>($"/api/osint/scans/{id}/export");
        Assert.Equal(id, export.GetProperty("scan").GetProperty("id").GetGuid());
        Assert.Equal(5, export.GetProperty("findings").GetArrayLength());
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.GetAsync($"/api/osint/scans/{id}/export?format=xml")).StatusCode);
    }

    [Fact]
    public async Task AScanCanBeStoppedAndDeleted()
    {
        using var admin = await _brain.AdminAsync();
        var scan = await OsintBrain.StartAsync(admin, OsintBrain.Body());
        var id = scan.GetProperty("id").GetGuid();
        var sf = _brain.SpiderFoot.LastId;

        var stopping = await admin.PostAsync($"/api/osint/scans/{id}/stop", null);
        Assert.Equal(HttpStatusCode.Accepted, stopping.StatusCode);
        Assert.Equal("Stopping", (await BrainFactory.Json(stopping)).GetProperty("state").GetString());
        Assert.Contains(sf, _brain.SpiderFoot.Stopped);
        Assert.Equal(HttpStatusCode.Conflict, (await admin.PostAsync($"/api/osint/scans/{id}/stop", null)).StatusCode);

        _brain.SpiderFoot.Finish(sf, "ABORTED");
        Assert.Equal("Aborted", (await OsintBrain.WaitAsync(admin, id, "Aborted")).GetProperty("state").GetString());

        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/osint/scans/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.GetAsync($"/api/osint/scans/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.DeleteAsync($"/api/osint/scans/{id}")).StatusCode);
        Assert.Contains("scan.delete", (await _brain.AuditAsync(admin)).Select(a => a.GetProperty("action").GetString()));
    }

    [Fact]
    public async Task ADeletedRunningScanIsStoppedInSpiderFoot()
    {
        using var admin = await _brain.AdminAsync();
        var scan = await OsintBrain.StartAsync(admin, OsintBrain.Body());

        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/osint/scans/{scan.GetProperty("id").GetGuid()}")).StatusCode);

        Assert.Contains(_brain.SpiderFoot.LastId, _brain.SpiderFoot.Stopped);
        Assert.Contains(_brain.SpiderFoot.LastId, _brain.SpiderFoot.Deleted);
    }

    [Fact]
    public async Task RetentionPurgesOldScansAndFindingsButKeepsTheAudit()
    {
        using var admin = await _brain.AdminAsync();
        await OsintBrain.SetAsync(admin, new { retentionDays = 7 });
        var old = await OsintBrain.StartAsync(admin, OsintBrain.Body("old.example.org"));
        var oldSf = _brain.SpiderFoot.LastId;
        _brain.SpiderFoot.Finish(oldSf, rows: OsintBrainRows.One());
        var oldId = old.GetProperty("id").GetGuid();
        await OsintBrain.WaitAsync(admin, oldId, "Finished");
        var fresh = await OsintBrain.StartAsync(admin, OsintBrain.Body("fresh.example.org"));
        var freshId = fresh.GetProperty("id").GetGuid();
        _brain.SpiderFoot.Finish(_brain.SpiderFoot.LastId, rows: OsintBrainRows.One());
        await OsintBrain.WaitAsync(admin, freshId, "Finished");
        var running = await OsintBrain.StartAsync(admin, OsintBrain.Body("running.example.org"));

        // Not yet: both ended within the retention.
        Assert.Equal(0, await _brain.Service.PurgeAsync(default));

        await _brain.AgeAsync(oldId, DateTimeOffset.UtcNow.AddDays(-8));
        await _brain.AgeAsync(running.GetProperty("id").GetGuid(), DateTimeOffset.UtcNow.AddDays(-30)); // a running scan is never purged
        Assert.Equal(1, await _brain.Service.PurgeAsync(default));

        Assert.Equal(HttpStatusCode.NotFound, (await admin.GetAsync($"/api/osint/scans/{oldId}")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await admin.GetAsync($"/api/osint/scans/{freshId}")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await admin.GetAsync($"/api/osint/scans/{running.GetProperty("id").GetGuid()}")).StatusCode);
        await _brain.SqlAsync(async db =>
        {
            Assert.Equal(0, await db.Set<OsintFinding>().IgnoreQueryFilters().CountAsync(f => f.ScanId == oldId));
            Assert.True(await db.Set<OsintFinding>().IgnoreQueryFilters().AnyAsync(f => f.ScanId == freshId));
        });
        Assert.Contains(oldSf, _brain.SpiderFoot.Deleted);
        var purge = (await _brain.AuditAsync(admin, "scan.purge")).Single();
        Assert.Equal("old.example.org", purge.GetProperty("target").GetString());
        Assert.Contains((await _brain.AuditAsync(admin, "scan.start")), a => a.GetProperty("scanId").GetGuid() == oldId);
    }

    [Fact]
    public async Task ResultsAreVisibleOnlyToTheOwnerAccount()
    {
        using var alice = await _brain.AdminAsync();
        await _brain.Factory.CreateAccountAsync(alice, "boss", AccountRole.Admin);
        using var boss = await _brain.Factory.LoginAsync("boss");
        var scan = await OsintBrain.StartAsync(alice, OsintBrain.Body());
        var id = scan.GetProperty("id").GetGuid();
        _brain.SpiderFoot.Finish(_brain.SpiderFoot.LastId, rows: OsintBrainRows.One());
        await OsintBrain.WaitAsync(alice, id, "Finished");

        // Another admin sees nothing of it (the audit, by design, is the one thing admins share).
        Assert.Equal(HttpStatusCode.NotFound, (await boss.GetAsync($"/api/osint/scans/{id}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await boss.GetAsync($"/api/osint/scans/{id}/results")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await boss.GetAsync($"/api/osint/scans/{id}/export")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await boss.PostAsync($"/api/osint/scans/{id}/stop", null)).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await boss.DeleteAsync($"/api/osint/scans/{id}")).StatusCode);
        Assert.Equal(0, (await boss.GetFromJsonAsync<JsonElement>("/api/osint/scans")).GetArrayLength());
        Assert.Equal(1, (await alice.GetFromJsonAsync<JsonElement>("/api/osint/scans")).GetArrayLength());
        await _brain.SqlAsync(async db => Assert.Equal(0, await db.Set<OsintScan>().CountAsync())); // the account filter applies to the context too
        Assert.Equal(HttpStatusCode.OK, (await alice.GetAsync($"/api/osint/scans/{id}/results")).StatusCode);
    }

    [Fact]
    public async Task ASpiderFootThatIsDownIsReportedAndAFailedStartIsKept()
    {
        using var admin = await _brain.AdminAsync();
        _brain.SpiderFoot.Down = true;

        await OsintBrain.StartAsync(admin, OsintBrain.Body(), HttpStatusCode.BadGateway);
        Assert.Contains("unreachable", (await _brain.AuditAsync(admin, "scan.refused")).Single().GetProperty("detail").GetString(), StringComparison.Ordinal);

        // A scan that is running while SpiderFoot goes away stays Running (it is looked at again later).
        _brain.SpiderFoot.Down = false;
        var scan = await OsintBrain.StartAsync(admin, OsintBrain.Body());
        _brain.SpiderFoot.Down = true;
        await Task.Delay(300);
        Assert.Equal("Running", (await admin.GetFromJsonAsync<JsonElement>($"/api/osint/scans/{scan.GetProperty("id").GetGuid()}")).GetProperty("state").GetString());
    }

    [Fact]
    public async Task SettingsAreValidatedAndAdminOnly()
    {
        using var admin = await _brain.AdminAsync();

        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PutAsJsonAsync("/api/osint/settings", new { retentionDays = 0 })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PutAsJsonAsync("/api/osint/settings", new { maxConcurrentScans = 99 })).StatusCode);
        var settings = await admin.GetFromJsonAsync<JsonElement>("/api/osint/settings");
        Assert.Equal(30, settings.GetProperty("retentionDays").GetInt32());
        Assert.False(settings.GetProperty("includeKeyModules").GetBoolean());
    }
}

internal static class OsintBrainRows
{
    public static object[][] One() => [FakeSpiderFoot.Row("INTERNET_NAME", "www.example.org")];
}

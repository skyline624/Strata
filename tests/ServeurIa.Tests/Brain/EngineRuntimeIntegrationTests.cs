using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Tests.Engines;

namespace ServeurIa.Tests.Brain;

/// <summary>The whole brain on a simulated two-card host with the real FakeEngine process.</summary>
public class EngineRuntimeIntegrationTests
{
    private static BrainFactory NewFactory() =>
        new(enginesDir: FakeEngineProcess.BinDir, configure: s => s.AddSingleton<IHostProbe>(new FakeHostProbe(2)));

    private static async Task<JsonElement> GetAsync(HttpClient client, string path) => await client.GetFromJsonAsync<JsonElement>(path);

    [Fact]
    public async Task AdminSetsUpThenAnEngineStartsOnLeaseAndShowsInTheSchedulerThenIsReleased()
    {
        using var factory = NewFactory();
        using var admin = await factory.AdminAsync();
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(60));

        var host = await GetAsync(admin, "/api/host");
        Assert.Equal(2, host.GetProperty("gpus").GetArrayLength());
        var engines = await GetAsync(admin, "/api/engines");
        Assert.Equal("fake-engine", engines[0].GetProperty("id").GetString());
        var modules = await GetAsync(admin, "/api/modules");
        Assert.True(modules.EnumerateArray().Single(m => m.GetProperty("id").GetString() == "llm").GetProperty("enabled").GetBoolean());
        Assert.Equal(0, (await GetAsync(admin, "/api/scheduler")).GetProperty("instances").GetArrayLength());

        var scheduler = factory.Services.GetRequiredService<IScheduler>();
        var request = new WorkRequest(Guid.NewGuid(), "llm", "fake-engine", null, WorkPriority.Interactive, await factory.AccountIdAsync("admin"));
        await using var lease = await scheduler.AcquireAsync(request, timeout.Token);

        // The snapshot is republished just after the lease is granted.
        JsonElement busy = default;
        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            busy = (await GetAsync(admin, "/api/scheduler")).GetProperty("instances").EnumerateArray().SingleOrDefault();
            return busy.ValueKind == JsonValueKind.Object && busy.GetProperty("state").GetString() == "Busy";
        }));
        Assert.Equal("fake-engine", busy.GetProperty("engineId").GetString());
        Assert.Equal(1, busy.GetProperty("activeLeases").GetInt32());
        Assert.NotEqual(0, busy.GetProperty("processId").GetInt32());
        Assert.Equal(lease.Instance.Id, busy.GetProperty("id").GetGuid());

        await lease.DisposeAsync();

        Assert.True(await BrainFactory.WaitUntil(async () =>
        {
            var instance = (await GetAsync(admin, "/api/scheduler")).GetProperty("instances").EnumerateArray().SingleOrDefault();
            return instance.ValueKind == JsonValueKind.Object
                && instance.GetProperty("state").GetString() == "Ready"
                && instance.GetProperty("activeLeases").GetInt32() == 0;
        }));
    }

    [Fact]
    public async Task ReadsNeedTheConsoleOrAnAdminKeyAndWritesNeedAnAdmin()
    {
        using var factory = NewFactory();
        using var admin = await factory.AdminAsync();
        await factory.CreateAccountAsync(admin, "alice");
        using var alice = await factory.LoginAsync("alice");
        using var anonymous = factory.NewClient();
        using var adminKey = factory.KeyClient(await factory.CreateKeyAsync(admin, "admin"));
        using var llmKey = factory.KeyClient(await factory.CreateKeyAsync(admin, "llm"));
        string[] reads = ["/api/host", "/api/engines", "/api/scheduler", "/api/modules", "/api/profiles"];
        using var yaml = new StringContent("profiles: []", Encoding.UTF8, "application/yaml");

        foreach (var path in reads)
        {
            Assert.Equal(HttpStatusCode.Unauthorized, (await anonymous.GetAsync(path)).StatusCode);
            Assert.Equal(HttpStatusCode.OK, (await alice.GetAsync(path)).StatusCode);
            Assert.Equal(HttpStatusCode.OK, (await adminKey.GetAsync(path)).StatusCode);
            Assert.Equal(HttpStatusCode.Forbidden, (await llmKey.GetAsync(path)).StatusCode);
        }

        Assert.Equal(HttpStatusCode.Forbidden, (await alice.PutAsJsonAsync("/api/modules", new { enabled = new[] { "llm" } })).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await alice.PostAsync("/api/profiles/normal/activate", null)).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await alice.GetAsync("/api/config/export")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await llmKey.PostAsync("/api/modules/llm/selftest", null)).StatusCode);

        Assert.Equal(HttpStatusCode.OK, (await admin.PutAsJsonAsync("/api/modules", new { enabled = new[] { "llm" } })).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await adminKey.PutAsJsonAsync("/api/modules", new { enabled = new[] { "llm" } })).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await admin.GetAsync("/api/config/export")).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsync("/api/config/import", yaml)).StatusCode);
    }

    [Fact]
    public async Task SelftestPassesForAModuleWithAValidEngineAndNoPendingModel()
    {
        using var factory = NewFactory();
        using var admin = await factory.AdminAsync();

        var result = await BrainFactory.Json(await admin.PostAsync("/api/modules/llm/selftest", null));

        Assert.True(result.GetProperty("ok").GetBoolean());
        Assert.Equal(HttpStatusCode.NotFound, (await admin.PostAsync("/api/modules/nope/selftest", null)).StatusCode);
    }

    [Fact]
    public async Task AnAdminStopsAnIdleEngineButNeverOneInUse()
    {
        using var factory = NewFactory();
        using var admin = await factory.AdminAsync();
        await factory.CreateAccountAsync(admin, "alice");
        using var alice = await factory.LoginAsync("alice");
        var scheduler = factory.Services.GetRequiredService<IScheduler>();
        var request = new WorkRequest(Guid.NewGuid(), "llm", "fake-engine", null, WorkPriority.Interactive, await factory.AccountIdAsync("admin"));
        var lease = await scheduler.AcquireAsync(request, CancellationToken.None);
        var stop = $"/api/scheduler/instances/{lease.Instance.Id}/stop";

        Assert.Equal(HttpStatusCode.Forbidden, (await alice.PostAsync(stop, null)).StatusCode);
        Assert.Equal(HttpStatusCode.Conflict, (await admin.PostAsync(stop, null)).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.PostAsync($"/api/scheduler/instances/{Guid.NewGuid()}/stop", null)).StatusCode);
        Assert.Single(scheduler.Snapshot.Instances);

        await lease.DisposeAsync();
        Assert.True(await BrainFactory.WaitUntil(() => Task.FromResult(scheduler.Snapshot.Instances is [{ Leases: 0 }])));
        Assert.Equal(HttpStatusCode.Accepted, (await admin.PostAsync(stop, null)).StatusCode);

        Assert.True(await BrainFactory.WaitUntil(() => Task.FromResult(scheduler.Snapshot.Instances.Count == 0)));
        await using var scope = factory.Services.CreateAsyncScope();
        var audit = await scope.ServiceProvider.GetRequiredService<BrainDbContext>().AuditLog.SingleAsync(a => a.Action == "scheduler.stop");
        Assert.Equal(await factory.AccountIdAsync("admin"), audit.AccountId);
        Assert.Contains(lease.Instance.Id.ToString(), audit.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public async Task TheIdleTimeoutIsASettingOfAdmins()
    {
        using var factory = NewFactory();
        using var admin = await factory.AdminAsync();
        await factory.CreateAccountAsync(admin, "alice");
        using var alice = await factory.LoginAsync("alice");

        Assert.Equal(900, (await GetAsync(alice, "/api/scheduler/settings")).GetProperty("idleTimeoutSeconds").GetInt32());
        Assert.Equal(HttpStatusCode.Forbidden, (await alice.PutAsJsonAsync("/api/scheduler/settings", new { idleTimeoutSeconds = 0 })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PutAsJsonAsync("/api/scheduler/settings", new { idleTimeoutSeconds = -1 })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PutAsJsonAsync("/api/scheduler/settings", new { idleTimeoutSeconds = 8 * 24 * 3600 })).StatusCode);

        Assert.Equal(HttpStatusCode.OK, (await admin.PutAsJsonAsync("/api/scheduler/settings", new { idleTimeoutSeconds = 0 })).StatusCode);
        Assert.Equal(0, (await GetAsync(alice, "/api/scheduler/settings")).GetProperty("idleTimeoutSeconds").GetInt32());
        await using var scope = factory.Services.CreateAsyncScope();
        Assert.Equal("0", (await scope.ServiceProvider.GetRequiredService<BrainDbContext>().AuditLog.SingleAsync(a => a.Action == "scheduler.idle-timeout")).Detail);
    }
}

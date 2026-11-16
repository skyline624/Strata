using ServeurIa.Core.Engines;
using ServeurIa.Core.Scheduling;

namespace ServeurIa.Tests.Runtime;

/// <summary>Pure scenarios: which instances are unloaded for idleness at a given time.</summary>
public class IdlePolicyTests
{
    private static readonly DateTimeOffset T0 = new(2026, 1, 1, 12, 0, 0, TimeSpan.Zero);
    private static readonly TimeSpan Timeout = TimeSpan.FromMinutes(15);
    private const int DefaultSeconds = 15 * 60;

    private static EngineManifest Engine(string id, int? idleTimeoutSeconds = null) =>
        TestKit.FakeManifest(id: id) with
        {
            Requirements = TestKit.FakeManifest(id: id).Requirements with { IdleTimeoutSeconds = idleTimeoutSeconds },
        };

    private static PlacedInstance Instance(string engineId = "maya", InstanceState state = InstanceState.Ready, int leases = 0, DateTimeOffset? lastUsed = null) =>
        new(Guid.NewGuid(), engineId, null, state, [0, 1], 22000, 88000, leases, 1, lastUsed ?? T0);

    private static IReadOnlyList<Guid> Expired(DateTimeOffset now, int defaultSeconds, IReadOnlyList<EngineManifest> catalog, params PlacedInstance[] instances) =>
        IdlePolicy.Expired(instances, catalog, now, defaultSeconds);

    [Fact]
    public void StaysLoadedUpToTheTimeoutAndIsUnloadedJustAfter()
    {
        var maya = Instance();

        Assert.Empty(Expired(T0 + Timeout - TimeSpan.FromMilliseconds(1), DefaultSeconds, [Engine("maya")], maya));
        Assert.Empty(Expired(T0 + Timeout, DefaultSeconds, [Engine("maya")], maya));
        Assert.Equal([maya.Id], Expired(T0 + Timeout + TimeSpan.FromMilliseconds(1), DefaultSeconds, [Engine("maya")], maya));
    }

    [Fact]
    public void AnInstanceWithALeaseIsNeverUnloaded()
    {
        // The count includes leases still waiting for the engine to be ready.
        var busy = Instance(leases: 1);

        Assert.Empty(Expired(T0 + TimeSpan.FromDays(30), DefaultSeconds, [Engine("maya")], busy));
        Assert.False(IdlePolicy.Watching([busy], [Engine("maya")], DefaultSeconds));
    }

    [Theory]
    [InlineData(InstanceState.Starting)]
    [InlineData(InstanceState.Stopping)]
    [InlineData(InstanceState.Failed)]
    public void OnlyAReadyInstanceIsUnloaded(InstanceState state)
    {
        Assert.Empty(Expired(T0 + TimeSpan.FromDays(30), DefaultSeconds, [Engine("maya")], Instance(state: state)));
    }

    [Fact]
    public void ZeroMeansNever()
    {
        var maya = Instance();

        Assert.Empty(Expired(T0 + TimeSpan.FromDays(365), 0, [Engine("maya")], maya));
        Assert.False(IdlePolicy.Watching([maya], [Engine("maya")], 0));
        Assert.True(IdlePolicy.Watching([maya], [Engine("maya")], DefaultSeconds));
    }

    [Fact]
    public void TheManifestOverridesTheSetting()
    {
        var quick = Instance("quick");
        var pinned = Instance("pinned");
        var catalog = new[] { Engine("quick", idleTimeoutSeconds: 60), Engine("pinned", idleTimeoutSeconds: 0) };
        var afterOneMinute = T0 + TimeSpan.FromSeconds(61);

        Assert.Equal([quick.Id], Expired(afterOneMinute, DefaultSeconds, catalog, quick, pinned));
        Assert.Equal([quick.Id], Expired(afterOneMinute, 0, catalog, quick, pinned)); // setting 0 does not stop an engine that asks for a timeout
        Assert.Empty(Expired(T0 + TimeSpan.FromDays(30), DefaultSeconds, catalog, pinned));
    }

    [Fact]
    public void EachInstanceHasItsOwnClock()
    {
        var old = Instance(lastUsed: T0);
        var recent = Instance(lastUsed: T0 + TimeSpan.FromMinutes(10));

        Assert.Equal([old.Id], Expired(T0 + TimeSpan.FromMinutes(16), DefaultSeconds, [Engine("maya")], old, recent));
    }
}

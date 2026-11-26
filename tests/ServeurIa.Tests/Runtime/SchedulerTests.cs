using Microsoft.Extensions.Time.Testing;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Engines;

namespace ServeurIa.Tests.Runtime;

/// <summary>End to end: scheduler, supervisor and real FakeEngine processes on a simulated host.</summary>
public class SchedulerTests
{
    private static EngineManifest OneCardEngine(string id = "fake-engine", string module = "llm", int vramMib = 20000, int startupTimeoutSeconds = 30, IDictionary<string, string>? env = null) =>
        TestKit.FakeManifest(env, startupTimeoutSeconds, gpuMin: 1, gpuMax: 1, vramMibPerGpu: vramMib, id: id, module: module);

    [Fact]
    public async Task AcquiresAReleasesAndReusesTheSameEngine()
    {
        await using var h = new RuntimeHarness(2, OneCardEngine());

        var first = await h.AcquireAsync();
        Assert.Equal(InstanceState.Ready, first.Instance.State);
        Assert.Equal([0], first.Gpus);
        var snapshot = await h.WaitForSnapshotAsync(s => s.Instances is [{ Leases: 1 }]);
        Assert.Equal("normal", snapshot.ActiveProfile);
        Assert.Contains(first.Instance.Id, snapshot.Gpus[0].Owners);
        Assert.Equal(24576 - 20000, snapshot.Gpus[0].VramFreeMib);

        var firstId = first.Instance.Id;
        await first.DisposeAsync();
        var second = await h.AcquireAsync();
        Assert.Equal(firstId, second.Instance.Id); // reused: no second process
        Assert.Single(h.Supervisor.Instances);

        // The engine allows one request at a time: a concurrent one gets the other card.
        var third = await h.AcquireAsync();
        Assert.NotEqual(firstId, third.Instance.Id);
        Assert.Equal([1], third.Gpus);

        // Both cards are busy: the next request waits, with a reason, until a lease is released.
        var waiting = h.AcquireAsync();
        var queued = await h.WaitForSnapshotAsync(s => s.Queue.Count == 1 && s.Queue[0].WaitReason is not null);
        Assert.False(waiting.IsCompleted);
        Assert.Contains("VRAM", queued.Queue[0].WaitReason, StringComparison.Ordinal);

        await second.DisposeAsync();
        var fourth = await waiting;
        Assert.Equal(firstId, fourth.Instance.Id);
        Assert.Empty((await h.WaitForSnapshotAsync(s => s.Queue.Count == 0)).Queue);
    }

    [Fact]
    public async Task ACancelledQueuedRequestLeavesTheQueue()
    {
        await using var h = new RuntimeHarness(1, OneCardEngine());
        var held = await h.AcquireAsync();

        using var cts = new CancellationTokenSource();
        var waiting = h.Scheduler.AcquireAsync(RuntimeHarness.Request(), cts.Token);
        await h.WaitForSnapshotAsync(s => s.Queue.Count == 1);

        await cts.CancelAsync();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => waiting);
        await h.WaitForSnapshotAsync(s => s.Queue.Count == 0);

        // Releasing now must not hand the engine to the cancelled request: the next request gets it.
        await held.DisposeAsync();
        var next = await h.AcquireAsync();
        Assert.Equal(held.Instance.Id, next.Instance.Id);
        Assert.Single(h.Supervisor.Instances);
        Assert.Equal(1, (await h.WaitForSnapshotAsync(s => s.Instances is [{ Leases: 1 }])).Instances[0].Leases);
    }

    [Fact]
    public async Task InteractiveRequestsAreServedBeforeBatchOnes()
    {
        await using var h = new RuntimeHarness(1, OneCardEngine());
        var held = await h.AcquireAsync();
        var batch = h.AcquireAsync(RuntimeHarness.Request(priority: WorkPriority.Batch));
        await h.WaitForSnapshotAsync(s => s.Queue.Count == 1);
        var interactive = h.AcquireAsync(RuntimeHarness.Request(priority: WorkPriority.Interactive));
        await h.WaitForSnapshotAsync(s => s.Queue.Count == 2);

        await held.DisposeAsync();

        var interactiveLease = await interactive;
        await Task.Delay(300);
        Assert.False(batch.IsCompleted, "the batch request waits for the interactive one");
        await interactiveLease.DisposeAsync();
        await batch;
    }

    [Fact]
    public async Task AnIdleEngineIsEvictedToMakeRoomForAnother()
    {
        var a = OneCardEngine("engine-a", "llm", vramMib: 20000);
        var b = OneCardEngine("engine-b", "audio", vramMib: 20000);
        await using var h = new RuntimeHarness(1, a, b);
        var leaseA = await h.AcquireAsync(RuntimeHarness.Request("llm"));
        var instanceA = leaseA.Instance;
        await leaseA.DisposeAsync();

        var leaseB = await h.AcquireAsync(RuntimeHarness.Request("audio"));

        Assert.Equal("engine-b", leaseB.Instance.EngineId);
        Assert.Equal(InstanceState.Stopped, instanceA.State);
        Assert.Equal("engine-b", Assert.Single(h.Supervisor.Instances).EngineId);
        TestKit.AssertProcessGone(instanceA.ProcessId);
    }

    private sealed class SimulatedStandby : IEngineStandby
    {
        public List<(Guid Id, bool Sleeping)> Transitions { get; } = [];

        public Task SetSleepingAsync(EngineInstance instance, bool sleeping)
        {
            Transitions.Add((instance.Id, sleeping));
            return Task.CompletedTask;
        }
    }

    [Fact]
    public async Task AnIdleWarmEngineSleepsAndRestartsInferenceInTheSameProcess()
    {
        var llm = OneCardEngine("warm-llm", "llm");
        llm = llm with { Requirements = llm.Requirements with { SupportsStandby = true } };
        var image = OneCardEngine("image", "image");
        var standby = new SimulatedStandby();
        await using var h = new RuntimeHarness(1, TimeSpan.FromSeconds(5), TimeProvider.System, standby, llm, image);
        var first = await h.AcquireAsync();
        var next = h.AcquireAsync(RuntimeHarness.Request("image"));
        await h.WaitForSnapshotAsync(s => s.Queue.Count == 1);
        Assert.Empty(standby.Transitions);
        await first.DisposeAsync();

        var imageLease = await next;
        var snapshot = await h.WaitForSnapshotAsync(s => s.Instances.Any(i => i.State == InstanceState.Sleeping));
        Assert.Equal(0, Assert.Single(snapshot.Instances, i => i.Id == first.Instance.Id).VramMibPerGpu);
        await imageLease.DisposeAsync();

        await using var resumed = await h.AcquireAsync();
        Assert.Equal(first.Instance.Id, resumed.Instance.Id);
        Assert.Equal([(first.Instance.Id, true), (first.Instance.Id, false)], standby.Transitions);
    }

    [Fact]
    public async Task AnEngineInUseIsNeverEvicted()
    {
        var a = OneCardEngine("engine-a", "llm", vramMib: 20000);
        var b = OneCardEngine("engine-b", "audio", vramMib: 20000);
        await using var h = new RuntimeHarness(1, a, b);
        var leaseA = await h.AcquireAsync(RuntimeHarness.Request("llm"));

        var waiting = h.AcquireAsync(RuntimeHarness.Request("audio"));
        await Task.Delay(1500);

        Assert.False(waiting.IsCompleted);
        Assert.Equal(InstanceState.Ready, leaseA.Instance.State);
        await leaseA.DisposeAsync();
        Assert.Equal("engine-b", (await waiting).Instance.EngineId);
    }

    [Fact]
    public async Task ARequestForTheLoadedEngineGoesBeforeOneThatWouldUnloadIt()
    {
        var a = OneCardEngine("engine-a", "llm", vramMib: 20000);
        var b = OneCardEngine("engine-b", "audio", vramMib: 20000);
        await using var h = new RuntimeHarness(1, a, b);
        var leaseA = await h.AcquireAsync(RuntimeHarness.Request("llm"));
        var audio = h.AcquireAsync(RuntimeHarness.Request("audio"));
        await h.WaitForSnapshotAsync(s => s.Queue.Count == 1);
        var llm = h.AcquireAsync(RuntimeHarness.Request("llm"));
        await h.WaitForSnapshotAsync(s => s.Queue.Count == 2);

        await leaseA.DisposeAsync();

        var secondA = await llm;
        Assert.Equal(leaseA.Instance.Id, secondA.Instance.Id); // engine-a kept, not reloaded
        Assert.False(audio.IsCompleted);
        await secondA.DisposeAsync();
        Assert.Equal("engine-b", (await audio).Instance.EngineId);
    }

    [Fact]
    public async Task ARequestFailsWhenItsEngineNeverBecomesReady()
    {
        var slow = OneCardEngine(startupTimeoutSeconds: 1, env: new Dictionary<string, string> { ["FAKE_ENGINE_STARTUP_DELAY_MS"] = "60000" });
        await using var h = new RuntimeHarness(1, slow);

        var error = await Assert.ThrowsAsync<EngineStartException>(() => h.AcquireAsync());

        Assert.Contains("startup timeout", error.Message, StringComparison.Ordinal);
        await h.WaitForSnapshotAsync(s => s.Instances.Count == 0 && s.Queue.Count == 0);
    }

    [Fact]
    public async Task ARequestThatCanNeverBeServedIsRejected()
    {
        await using var h = new RuntimeHarness(1, OneCardEngine());

        await Assert.ThrowsAsync<SchedulerRejectedException>(() => h.AcquireAsync(RuntimeHarness.Request("studio")));
        await Assert.ThrowsAsync<SchedulerRejectedException>(() => h.AcquireAsync(RuntimeHarness.Request(engineId: "nope")));
    }

    [Fact]
    public async Task AHotCardMakesTheRequestWaitUntilItCoolsDown()
    {
        await using var h = new RuntimeHarness(1, OneCardEngine());
        h.Probe.SetGpu(0, temperatureC: 92);

        var waiting = h.AcquireAsync();
        var snapshot = await h.WaitForSnapshotAsync(s => s.Queue.Count == 1 && s.Queue[0].WaitReason is not null);
        Assert.Contains("85 C", snapshot.Queue[0].WaitReason, StringComparison.Ordinal);

        h.Probe.SetGpu(0, temperatureC: 60); // no event announces it: the periodic re-evaluation sees it

        Assert.Equal([0], (await waiting).Gpus);
    }

    [Fact]
    public async Task SubscribersGetTheCurrentSnapshotThenEveryChange()
    {
        await using var h = new RuntimeHarness(1, OneCardEngine());
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        await using var events = h.Scheduler.SubscribeAsync(cts.Token).GetAsyncEnumerator(cts.Token);
        Assert.True(await events.MoveNextAsync());

        var lease = await h.AcquireAsync();

        while (events.Current.Instances is not [{ Leases: 1 }])
        {
            Assert.True(await events.MoveNextAsync());
        }

        Assert.Equal(lease.Instance.Id, events.Current.Instances[0].Id);
    }

    private static readonly TimeSpan DefaultIdleTimeout = TimeSpan.FromSeconds(IdlePolicy.DefaultTimeoutSeconds);

    /// <summary>Returns once the scheduler has evaluated everything sent before (the drain waits for an evaluation).</summary>
    private static Task EvaluatedAsync(RuntimeHarness h) => h.Scheduler.DrainDisallowedAsync(CancellationToken.None);

    [Fact]
    public async Task AnEngineIdleForLongerThanTheTimeoutIsUnloaded()
    {
        var time = new FakeTimeProvider();
        await using var h = new RuntimeHarness(1, TimeSpan.FromSeconds(5), time, OneCardEngine());
        var lease = await h.AcquireAsync();
        var instance = lease.Instance;

        // A lease stops the clock, however long it lasts.
        time.Advance(TimeSpan.FromHours(2));
        await EvaluatedAsync(h);
        Assert.Equal(InstanceState.Ready, instance.State);
        Assert.Single((await h.WaitForSnapshotAsync(s => s.Instances is [{ Leases: 1 }])).Instances);

        // The clock restarts at the release; exactly the timeout is not "longer than".
        await lease.DisposeAsync();
        await h.WaitForSnapshotAsync(s => s.Instances is [{ Leases: 0 }]);
        time.Advance(DefaultIdleTimeout);
        await EvaluatedAsync(h);
        Assert.Equal(InstanceState.Ready, instance.State);

        time.Advance(TimeSpan.FromSeconds(1)); // no request, no event: the scheduler's own clock notices
        await h.WaitForSnapshotAsync(s => s.Instances.Count == 0);

        Assert.Equal(InstanceState.Stopped, instance.State);
        TestKit.AssertProcessGone(instance.ProcessId);
    }

    [Fact]
    public async Task ATimeoutOfZeroNeverUnloads()
    {
        var time = new FakeTimeProvider();
        await using var h = new RuntimeHarness(1, TimeSpan.FromSeconds(5), time, OneCardEngine());
        await h.Settings.SetAsync(IdlePolicy.SettingKey, 0, CancellationToken.None);
        var lease = await h.AcquireAsync();
        await lease.DisposeAsync();
        await h.WaitForSnapshotAsync(s => s.Instances is [{ Leases: 0 }]);

        time.Advance(TimeSpan.FromDays(30));
        await EvaluatedAsync(h);

        Assert.Equal(InstanceState.Ready, lease.Instance.State);
        Assert.Single(h.Scheduler.Snapshot.Instances);
    }

    [Fact]
    public async Task ARequestDuringAnIdleUnloadWaitsThenGetsAFreshInstance()
    {
        var time = new FakeTimeProvider();
        // The engine ignores the Shutdown RPC, so the stop lasts the whole grace: a window to send the request in.
        var stubborn = OneCardEngine(env: new Dictionary<string, string> { ["FAKE_ENGINE_IGNORE_SHUTDOWN"] = "1" });
        await using var h = new RuntimeHarness(1, TimeSpan.FromSeconds(2), time, stubborn);
        var first = await h.AcquireAsync();
        await first.DisposeAsync();
        await h.WaitForSnapshotAsync(s => s.Instances is [{ Leases: 0 }]);

        time.Advance(DefaultIdleTimeout + TimeSpan.FromSeconds(1));
        var stopping = await h.WaitForSnapshotAsync(s => s.Instances is [{ State: InstanceState.Stopping }]);
        Assert.Equal(StopReason.Idle, stopping.Instances[0].StopReason);

        var second = h.AcquireAsync();
        var queued = await h.WaitForSnapshotAsync(s => s.Queue.Count == 1 && s.Queue[0].WaitReason is not null);
        Assert.Contains("to stop", queued.Queue[0].WaitReason, StringComparison.Ordinal);
        Assert.False(second.IsCompleted);

        var lease = await second;
        Assert.NotEqual(first.Instance.Id, lease.Instance.Id);
        Assert.Equal(InstanceState.Ready, lease.Instance.State);
        Assert.Equal(InstanceState.Stopped, first.Instance.State);
        Assert.Null(h.Scheduler.Snapshot.Instances.Single().StopReason);
    }

    [Fact]
    public async Task AnInstanceInUseCannotBeStoppedManuallyAnIdleOneCan()
    {
        await using var h = new RuntimeHarness(1, OneCardEngine());
        var lease = await h.AcquireAsync();
        var instance = lease.Instance;

        Assert.Equal(StopOutcome.InUse, await h.Scheduler.StopInstanceAsync(instance.Id, CancellationToken.None));
        Assert.Equal(InstanceState.Ready, instance.State);

        await lease.DisposeAsync();
        Assert.Equal(StopOutcome.Stopping, await h.Scheduler.StopInstanceAsync(instance.Id, CancellationToken.None));
        await h.WaitForSnapshotAsync(s => s.Instances.Count == 0);
        Assert.Equal(InstanceState.Stopped, instance.State);
        TestKit.AssertProcessGone(instance.ProcessId);

        Assert.Equal(StopOutcome.NotFound, await h.Scheduler.StopInstanceAsync(instance.Id, CancellationToken.None));
        Assert.Equal(StopOutcome.NotFound, await h.Scheduler.StopInstanceAsync(Guid.NewGuid(), CancellationToken.None));
    }
}

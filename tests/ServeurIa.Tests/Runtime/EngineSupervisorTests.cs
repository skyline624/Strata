using System.Collections.Concurrent;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Models;
using ServeurIa.Infrastructure.Engines;

namespace ServeurIa.Tests.Runtime;

/// <summary>The real FakeEngine, launched from its manifest by the real supervisor.</summary>
public sealed class EngineSupervisorTests : IAsyncLifetime
{
    private readonly string _socketDir = TestKit.NewSocketDir();
    private readonly ConcurrentQueue<EngineEvent> _events = new();
    private EngineSupervisor? _supervisor;

    public Task InitializeAsync() => Task.CompletedTask;

    public async Task DisposeAsync()
    {
        if (_supervisor is not null)
        {
            await _supervisor.DisposeAsync();
        }

        if (Directory.Exists(_socketDir))
        {
            Directory.Delete(_socketDir, recursive: true);
        }
    }

    private EngineSupervisor Supervisor(EngineManifest manifest)
    {
        _supervisor = TestKit.NewSupervisor(new ListCatalog(manifest), _socketDir);
        _supervisor.Events += _events.Enqueue;
        return _supervisor;
    }

    private IEnumerable<EngineEventKind> Kinds => _events.Select(e => e.Kind);

    [Fact]
    public async Task RefusesAnEngineThatIsNotInstalled()
    {
        var supervisor = Supervisor(TestKit.FakeManifest() with { Installed = false });

        var error = await Assert.ThrowsAsync<EngineStartException>(() => supervisor.StartAsync("fake-engine", "normal", [0], CancellationToken.None));

        Assert.Contains("not installed", error.Message, StringComparison.Ordinal);
        Assert.Empty(supervisor.Instances);
    }

    [Fact]
    public async Task StartsTheProcessAndReportsReadyThroughHealth()
    {
        var supervisor = Supervisor(TestKit.FakeManifest());

        var instance = await supervisor.StartAsync("fake-engine", "normal", [1], CancellationToken.None);
        await TestKit.ReadyAsync(instance);

        Assert.Equal(InstanceState.Ready, instance.State);
        Assert.NotNull(instance.ProcessId);
        Assert.Equal([EngineEventKind.Started, EngineEventKind.Ready], Kinds);
        Assert.Same(instance, Assert.Single(supervisor.Instances));
        Assert.True(File.Exists(instance.SocketPath));
    }

    [Fact]
    public async Task PassesTheAssignedCardsAndPlaceholdersToTheProcess()
    {
        var supervisor = Supervisor(TestKit.FakeManifest());

        var instance = await supervisor.StartAsync("fake-engine", "normal", [1, 0], CancellationToken.None);
        await TestKit.ReadyAsync(instance);

        // {engineDir} and {socket} were substituted (the engine started and listens), and the cards were exported.
        await TestKit.WaitForLogLineAsync(instance, "CUDA_VISIBLE_DEVICES=1,0");
        Assert.StartsWith(_socketDir, instance.SocketPath, StringComparison.Ordinal);
    }

    [Fact]
    public async Task PassesTheModelsJsonOfTheModelThatIsReady()
    {
        var manifest = TestKit.FakeManifest() with
        {
            Models =
            [
                new ModelSpec("missing", "acme/missing", "main", new ModelLicense("mit", null), []),
                new ModelSpec("ready", "acme/ready", "main", new ModelLicense("mit", null), []),
            ],
        };
        _supervisor = TestKit.NewSupervisor(new ListCatalog(manifest), _socketDir, new StubModels("ready", "/data/run/models-ready.json"));

        var instance = await _supervisor.StartAsync("fake-engine", "normal", [], CancellationToken.None);
        await TestKit.ReadyAsync(instance);

        await TestKit.WaitForLogLineAsync(instance, "SERVEURIA_MODELS_JSON=/data/run/models-ready.json");
    }

    [Fact]
    public async Task ARunningEngineKeepsItsStartingStateForTheStartupDelay()
    {
        var supervisor = Supervisor(TestKit.FakeManifest(new Dictionary<string, string> { ["FAKE_ENGINE_STARTUP_DELAY_MS"] = "2000" }));

        var started = DateTime.UtcNow;
        var instance = await supervisor.StartAsync("fake-engine", "normal", [], CancellationToken.None);
        await Task.Delay(300);
        Assert.Equal(InstanceState.Starting, instance.State);

        await TestKit.ReadyAsync(instance);

        Assert.Equal(InstanceState.Ready, instance.State);
        Assert.True(DateTime.UtcNow - started >= TimeSpan.FromMilliseconds(1800));
    }

    [Fact]
    public async Task AnEngineThatIsNeverReadyFailsAtTheStartupTimeoutAndIsKilled()
    {
        var supervisor = Supervisor(TestKit.FakeManifest(
            new Dictionary<string, string> { ["FAKE_ENGINE_STARTUP_DELAY_MS"] = "60000" },
            startupTimeoutSeconds: 1));

        var instance = await supervisor.StartAsync("fake-engine", "normal", [], CancellationToken.None);
        var error = await Assert.ThrowsAsync<EngineStartException>(() => TestKit.ReadyAsync(instance));

        Assert.Contains("startup timeout", error.Message, StringComparison.Ordinal);
        await TestKit.WaitForStateAsync(instance, InstanceState.Failed);
        Assert.Contains("startup timeout", instance.FailureReason, StringComparison.Ordinal);
        Assert.Contains(EngineEventKind.Failed, Kinds);
        TestKit.AssertProcessGone(instance.ProcessId);
    }

    [Fact]
    public async Task ACrashBecomesFailedWithTheExitCodeAndTheLastLogLines()
    {
        var supervisor = Supervisor(TestKit.FakeManifest(new Dictionary<string, string> { ["FAKE_ENGINE_CRASH_AFTER_MS"] = "5000" })); // ready first, even on a slow CI runner

        var instance = await supervisor.StartAsync("fake-engine", "normal", [], CancellationToken.None);
        await TestKit.ReadyAsync(instance);
        await TestKit.WaitForStateAsync(instance, InstanceState.Failed);

        Assert.Equal(3, instance.ExitCode);
        Assert.Contains("code 3", instance.FailureReason, StringComparison.Ordinal);
        Assert.NotEmpty(instance.Log.Snapshot()); // the engine's own lines survive the crash
        Assert.Equal([EngineEventKind.Started, EngineEventKind.Ready, EngineEventKind.Failed], Kinds);
        Assert.Contains(instance, supervisor.Instances); // kept, with its log, for the console
        TestKit.AssertProcessGone(instance.ProcessId);
    }

    [Fact]
    public async Task ACrashedEngineIsNotRestarted()
    {
        var supervisor = Supervisor(TestKit.FakeManifest(new Dictionary<string, string> { ["FAKE_ENGINE_CRASH_AFTER_MS"] = "1000" }));

        var instance = await supervisor.StartAsync("fake-engine", "normal", [], CancellationToken.None);
        await TestKit.WaitForStateAsync(instance, InstanceState.Failed);
        await Task.Delay(1500);

        Assert.Single(Kinds, EngineEventKind.Started);
        Assert.Single(supervisor.Instances);
    }

    [Fact]
    public async Task ShutdownRpcStopsTheEngineCleanly()
    {
        var supervisor = Supervisor(TestKit.FakeManifest());
        var instance = await supervisor.StartAsync("fake-engine", "normal", [], CancellationToken.None);
        await TestKit.ReadyAsync(instance);

        var watch = System.Diagnostics.Stopwatch.StartNew();
        await supervisor.StopAsync(instance, TimeSpan.FromSeconds(10));

        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(9), "a clean stop does not use the whole grace period");
        Assert.Equal(InstanceState.Stopped, instance.State);
        Assert.Equal(0, instance.ExitCode);
        Assert.Equal([EngineEventKind.Started, EngineEventKind.Ready, EngineEventKind.Exited], Kinds);
        Assert.Empty(supervisor.Instances);
        Assert.False(File.Exists(instance.SocketPath));
        TestKit.AssertProcessGone(instance.ProcessId);
    }

    [Fact]
    public async Task AnEngineThatIgnoresShutdownIsKilledAfterTheGrace()
    {
        var supervisor = Supervisor(TestKit.FakeManifest(new Dictionary<string, string> { ["FAKE_ENGINE_IGNORE_SHUTDOWN"] = "1" }));
        var instance = await supervisor.StartAsync("fake-engine", "normal", [], CancellationToken.None);
        await TestKit.ReadyAsync(instance);

        var watch = System.Diagnostics.Stopwatch.StartNew();
        await supervisor.StopAsync(instance, TimeSpan.FromSeconds(1));

        Assert.True(watch.Elapsed >= TimeSpan.FromSeconds(1), "the grace period was respected before the kill");
        Assert.Equal(InstanceState.Stopped, instance.State);
        Assert.Contains(EngineEventKind.Exited, Kinds);
        TestKit.AssertProcessGone(instance.ProcessId);
    }

    [Fact]
    public async Task StoppingTwiceIsHarmless()
    {
        var supervisor = Supervisor(TestKit.FakeManifest());
        var instance = await supervisor.StartAsync("fake-engine", "normal", [], CancellationToken.None);
        await TestKit.ReadyAsync(instance);

        await Task.WhenAll(
            supervisor.StopAsync(instance, TimeSpan.FromSeconds(5)),
            supervisor.StopAsync(instance, TimeSpan.FromSeconds(5)));
        await supervisor.StopAsync(instance, TimeSpan.FromSeconds(5));

        Assert.Single(Kinds, EngineEventKind.Exited);
    }

    [Fact]
    public async Task DisposingTheSupervisorLeavesNoOrphan()
    {
        var supervisor = Supervisor(TestKit.FakeManifest(new Dictionary<string, string> { ["FAKE_ENGINE_IGNORE_SHUTDOWN"] = "1" }));
        var first = await supervisor.StartAsync("fake-engine", "normal", [], CancellationToken.None);
        var second = await supervisor.StartAsync("fake-engine", "normal", [], CancellationToken.None);
        await Task.WhenAll(TestKit.ReadyAsync(first), TestKit.ReadyAsync(second));

        await supervisor.DisposeAsync();

        Assert.Equal([InstanceState.Stopped, InstanceState.Stopped], [first.State, second.State]);
        TestKit.AssertProcessGone(first.ProcessId);
        TestKit.AssertProcessGone(second.ProcessId);
    }

    [Fact]
    public async Task AnUnknownEngineOrExecutableIsRefused()
    {
        var supervisor = Supervisor(TestKit.FakeManifest() with
        {
            Id = "broken",
            Runtime = new EngineRuntime(RuntimeKind.Native, ["definitely-not-a-program-xyz"], null, new Dictionary<string, string>()),
        });

        await Assert.ThrowsAsync<ArgumentException>(() => supervisor.StartAsync("nope", "normal", [], CancellationToken.None));
        await Assert.ThrowsAsync<EngineStartException>(() => supervisor.StartAsync("broken", "normal", [], CancellationToken.None));
        Assert.Empty(supervisor.Instances);
    }
}

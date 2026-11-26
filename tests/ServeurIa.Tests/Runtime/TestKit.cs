using System.Diagnostics;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Models;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Engines;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Infrastructure.Profiles;
using ServeurIa.Infrastructure.Scheduling;
using ServeurIa.Infrastructure.Settings;
using ServeurIa.Tests.Engines;

namespace ServeurIa.Tests.Runtime;

internal sealed class ListCatalog(params EngineManifest[] engines) : IEngineCatalog
{
    public IReadOnlyList<EngineManifest> All { get; } = engines;

    public EngineManifest? Find(string id) => All.FirstOrDefault(e => e.Id == id);
}

/// <summary>A model store with no models; only <paramref name="readyModel"/>, when set, is ready and described by <paramref name="modelsJson"/>.</summary>
internal sealed class StubModels(string? readyModel = null, string? modelsJson = null) : IModelStore
{
    public Task<IReadOnlyList<ModelStatus>> ListAsync(CancellationToken ct) => Task.FromResult<IReadOnlyList<ModelStatus>>([]);

    public Task<ModelStatus> AcceptLicenseAsync(string engineId, string modelId, Guid accountId, CancellationToken ct) => throw new NotSupportedException();

    public Task<Guid> StartDownloadAsync(string engineId, string modelId, Guid accountId, CancellationToken ct) => throw new NotSupportedException();

    public Task<Guid> ImportAsync(string engineId, string modelId, IReadOnlyDictionary<string, string> fileMap, IReadOnlyCollection<string>? alternatives, Guid accountId, CancellationToken ct) => throw new NotSupportedException();

    public Task<string?> WriteModelsJsonAsync(string engineId, string modelId, CancellationToken ct) =>
        Task.FromResult(modelId == readyModel ? modelsJson : null);
}

/// <summary>A whole runtime on a simulated host: real scheduler, real supervisor, real FakeEngine processes.</summary>
internal sealed class RuntimeHarness : IAsyncDisposable
{
    private readonly string _socketDir = TestKit.NewSocketDir();

    public RuntimeHarness(int gpuCount = 2, params EngineManifest[] engines)
        : this(gpuCount, TimeSpan.FromSeconds(5), TimeProvider.System, engines)
    {
    }

    public RuntimeHarness(int gpuCount, TimeSpan stopGrace, TimeProvider time, params EngineManifest[] engines)
        : this(gpuCount, stopGrace, time, null, engines)
    {
    }

    public RuntimeHarness(int gpuCount, TimeSpan stopGrace, TimeProvider time, IEngineStandby? standby, params EngineManifest[] engines)
    {
        Probe = new FakeHostProbe(gpuCount);
        Settings = new InMemorySettingsStore();
        Profiles = new ProfileService(Settings);
        Supervisor = TestKit.NewSupervisor(new ListCatalog(engines), _socketDir);
        Scheduler = new Scheduler(
            new ListCatalog(engines),
            Supervisor,
            Probe,
            Profiles,
            Settings,
            NullLogger<Scheduler>.Instance,
            time,
            new SchedulerTimings { Tick = TimeSpan.FromMilliseconds(200), StopGrace = stopGrace }, standby);
        Activator = new ProfileActivator(Profiles, Scheduler);
    }

    public FakeHostProbe Probe { get; }

    public InMemorySettingsStore Settings { get; }

    public ProfileService Profiles { get; }

    public EngineSupervisor Supervisor { get; }

    public Scheduler Scheduler { get; }

    public ProfileActivator Activator { get; }

    public static WorkRequest Request(string module = "llm", WorkPriority priority = WorkPriority.Interactive, string? engineId = null) =>
        new(Guid.NewGuid(), module, engineId, null, priority, Guid.NewGuid());

    public async Task<Lease> AcquireAsync(WorkRequest? request = null)
    {
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(60));
        return await Scheduler.AcquireAsync(request ?? Request(), cts.Token);
    }

    public async Task<SchedulerSnapshot> WaitForSnapshotAsync(Func<SchedulerSnapshot, bool> predicate)
    {
        var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(30);
        while (!predicate(Scheduler.Snapshot))
        {
            Assert.True(DateTime.UtcNow < deadline, "the scheduler never reached the expected state");
            await Task.Delay(25);
        }

        return Scheduler.Snapshot;
    }

    public async ValueTask DisposeAsync()
    {
        await Scheduler.DisposeAsync();
        await Supervisor.DisposeAsync();
        Profiles.Dispose();
        if (Directory.Exists(_socketDir))
        {
            Directory.Delete(_socketDir, recursive: true);
        }
    }
}

internal static class TestKit
{
    /// <summary>The real FakeEngine manifest (engine.yaml copied next to the built dll), with the knobs a test needs.</summary>
    public static EngineManifest FakeManifest(
        IDictionary<string, string>? env = null,
        int startupTimeoutSeconds = 30,
        int gpuMin = 0,
        int gpuMax = 1,
        int vramMibPerGpu = 0,
        int hostRamMib = 256,
        int maxConcurrency = 1,
        string id = "fake-engine",
        string module = "llm")
    {
        var manifest = ServeurIa.Infrastructure.Engines.ManifestLoader.LoadFile(Path.Combine(FakeEngineProcess.BinDir, "engine.yaml")).Manifest!;
        var mergedEnv = new Dictionary<string, string>(manifest.Runtime.Env);
        foreach (var (k, v) in env ?? new Dictionary<string, string>())
        {
            mergedEnv[k] = v;
        }

        return manifest with
        {
            Id = id,
            Module = module,
            EngineDir = FakeEngineProcess.BinDir,
            Runtime = manifest.Runtime with { Env = mergedEnv },
            Requirements = manifest.Requirements with
            {
                Gpus = new GpuRange(gpuMin, gpuMax),
                VramMibPerGpu = vramMibPerGpu,
                HostRamMib = hostRamMib,
                StartupTimeoutSeconds = startupTimeoutSeconds,
                MaxConcurrency = maxConcurrency,
            },
        };
    }

    public static string NewSocketDir() => Path.Combine(Path.GetTempPath(), "sia-t" + Guid.NewGuid().ToString("N")[..6]);

    public static EngineSupervisor NewSupervisor(IEngineCatalog catalog, string socketDir, IModelStore? models = null) =>
        new(
            catalog,
            Options.Create(new BrainOptions { DataDir = Path.Combine(socketDir, "data"), SocketDir = socketDir }),
            NullLogger<EngineSupervisor>.Instance,
            new SupervisorTimings { HealthPoll = TimeSpan.FromMilliseconds(50), TermWait = TimeSpan.FromSeconds(1) },
            models);

    public static async Task ReadyAsync(EngineInstance instance)
    {
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        await instance.WaitReadyAsync(cts.Token);
    }

    /// <summary>
    /// "Ready" travels by gRPC, the engine's log lines by its stdout (console logger queue, then the supervisor's reader):
    /// no ordering links the two, so a line logged before Ready can still be on its way when Ready is seen.
    /// </summary>
    public static async Task WaitForLogLineAsync(EngineInstance instance, string text, TimeSpan? timeout = null)
    {
        var deadline = DateTime.UtcNow + (timeout ?? TimeSpan.FromSeconds(30));
        while (!instance.Log.Snapshot().Any(line => line.Contains(text, StringComparison.Ordinal)))
        {
            Assert.True(DateTime.UtcNow < deadline, $"no log line contains '{text}'; log:{Environment.NewLine}{string.Join(Environment.NewLine, instance.Log.Snapshot())}");
            await Task.Delay(10);
        }
    }

    public static async Task WaitForStateAsync(EngineInstance instance, InstanceState state, TimeSpan? timeout = null)
    {
        var deadline = DateTime.UtcNow + (timeout ?? TimeSpan.FromSeconds(30));
        while (instance.State != state)
        {
            Assert.True(DateTime.UtcNow < deadline, $"engine stayed {instance.State}, expected {state}");
            await Task.Delay(25);
        }
    }

    /// <summary>The process of an engine must not survive it (no orphan).</summary>
    public static void AssertProcessGone(int? pid)
    {
        Assert.NotNull(pid);
        try
        {
            using var process = Process.GetProcessById(pid.Value);
            Assert.True(process.WaitForExit(5000), $"process {pid} is still running");
        }
        catch (ArgumentException)
        {
            // no such process: gone
        }
    }
}

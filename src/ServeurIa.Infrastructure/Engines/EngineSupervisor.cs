using System.Collections.Concurrent;
using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text.Json;
using Grpc.Core;
using Grpc.Net.Client;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using ServeurIa.Contracts.Engine.V1;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Models;
using EngineGrpc = ServeurIa.Contracts.Engine.V1.Engine;

namespace ServeurIa.Infrastructure.Engines;

public sealed record SupervisorTimings
{
    public TimeSpan HealthPoll { get; init; } = TimeSpan.FromMilliseconds(250);

    public TimeSpan HealthCallTimeout { get; init; } = TimeSpan.FromSeconds(2);

    /// <summary>How long to wait after SIGTERM before killing.</summary>
    public TimeSpan TermWait { get; init; } = TimeSpan.FromSeconds(10);
}

/// <summary>Launches engine processes from their manifest, watches them and stops them (Shutdown, SIGTERM, kill).</summary>
public sealed partial class EngineSupervisor : IEngineSupervisor, IAsyncDisposable
{
    private const int MaxKeptFailed = 20;
    private const int Sigterm = 15;
    private const string Setsid = "/usr/bin/setsid";

    private readonly IEngineCatalog _catalog;
    private readonly BrainOptions _options;
    private readonly ILogger<EngineSupervisor> _logger;
    private readonly SupervisorTimings _timings;
    private readonly IModelStore? _models;
    private readonly ConcurrentDictionary<Guid, Running> _running = new();
    private readonly ConcurrentQueue<EngineInstance> _failed = new();

    public EngineSupervisor(
        IEngineCatalog catalog,
        IOptions<BrainOptions> options,
        ILogger<EngineSupervisor> logger,
        SupervisorTimings? timings = null,
        IModelStore? models = null)
    {
        _models = models;
        _catalog = catalog;
        _options = options.Value;
        _logger = logger;
        _timings = timings ?? new SupervisorTimings();
    }

    public event Action<EngineEvent>? Events;

    public IReadOnlyCollection<EngineInstance> Instances => [.. _running.Values.Select(r => r.Instance), .. _failed];

    public async Task<EngineInstance> StartAsync(string engineId, string profile, IReadOnlyList<int> gpuIndexes, CancellationToken ct, string? modelId = null)
    {
        ct.ThrowIfCancellationRequested();
        var manifest = _catalog.Find(engineId) ?? throw new ArgumentException($"unknown engine '{engineId}'", nameof(engineId));
        if (!manifest.Installed)
        {
            throw new EngineStartException($"engine '{engineId}' is not installed: POST /api/engines/{engineId}/install first");
        }

        var modelsJson = await ModelsJsonAsync(manifest, modelId, ct);
        var socketDir = EffectiveSocketDir();
        Directory.CreateDirectory(socketDir);
        var socket = Path.Combine(socketDir, $"{engineId}-{Guid.NewGuid().ToString("N")[..8]}.sock");
        var instance = new EngineInstance(engineId, profile, gpuIndexes, socket);
        var process = new Process { StartInfo = BuildStartInfo(manifest, profile, gpuIndexes, socket, instance.Id, modelsJson, modelId), EnableRaisingEvents = true };
        var run = new Running(instance, manifest, process);
        process.OutputDataReceived += (_, e) => OnLine(run, e.Data, LogLevel.Information);
        process.ErrorDataReceived += (_, e) => OnLine(run, e.Data, LogLevel.Warning);
        process.Exited += (_, _) => run.Exited.TrySetResult();

        try
        {
            process.Start();
        }
        catch (Exception e) when (e is Win32Exception or InvalidOperationException)
        {
            process.Dispose();
            throw new EngineStartException($"cannot start engine '{engineId}': {e.Message}");
        }

        instance.ProcessId = process.Id;
        process.StandardInput.Close();
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        _running[instance.Id] = run;
        _logger.LogInformation("engine {Engine} started (pid {Pid}, GPUs [{Gpus}], socket {Socket})", engineId, process.Id, string.Join(',', gpuIndexes), socket);
        Raise(EngineEventKind.Started, instance);
        run.MonitorTask = Task.Run(() => MonitorAsync(run), CancellationToken.None);
        return instance;
    }

    public async Task StopAsync(EngineInstance instance, TimeSpan grace, CancellationToken ct = default)
    {
        if (!_running.TryGetValue(instance.Id, out var run))
        {
            return;
        }

        Task stop;
        lock (run.Gate)
        {
            run.StopRequested = true;
            instance.MarkStopping();
            run.StopTask ??= StopCoreAsync(run, grace);
            stop = run.StopTask;
        }

        await stop.WaitAsync(ct);
    }

    public async ValueTask DisposeAsync()
    {
        await Task.WhenAll(_running.Values.Select(r => StopAsync(r.Instance, TimeSpan.FromSeconds(3))));
    }

    private async Task StopCoreAsync(Running run, TimeSpan grace)
    {
        if (!run.Exited.Task.IsCompleted)
        {
            await TryShutdownRpcAsync(run, grace);
            if (!await WaitExitAsync(run, grace))
            {
                // SIGTERM reaches the whole group (the engine and what it spawned).
                if (OperatingSystem.IsLinux() && run.Process.Id is var pid && Kill(-pid, Sigterm) == 0)
                {
                    _logger.LogWarning("engine {Engine} ignored Shutdown; sent SIGTERM", run.Instance.EngineId);
                    await WaitExitAsync(run, _timings.TermWait);
                }

                if (!run.Exited.Task.IsCompleted)
                {
                    _logger.LogWarning("engine {Engine} did not stop; killing its process tree", run.Instance.EngineId);
                    KillTree(run);
                }
            }
        }

        await run.Done.Task;
    }

    private async Task TryShutdownRpcAsync(Running run, TimeSpan grace)
    {
        try
        {
            await run.Client.ShutdownAsync(
                new ShutdownRequest { GraceSeconds = (uint)Math.Max(1, Math.Ceiling(grace.TotalSeconds)) },
                deadline: DateTime.UtcNow + _timings.HealthCallTimeout);
        }
        catch (RpcException)
        {
            // engine not listening (yet) or already gone: the next steps deal with it
        }
    }

    private static async Task<bool> WaitExitAsync(Running run, TimeSpan timeout)
    {
        var finished = await Task.WhenAny(run.Exited.Task, Task.Delay(timeout));
        return finished == run.Exited.Task;
    }

    private static void KillTree(Running run)
    {
        try
        {
            run.Process.Kill(entireProcessTree: true);
        }
        catch (Exception e) when (e is InvalidOperationException or ObjectDisposedException)
        {
            // already exited
        }
    }

    private async Task MonitorAsync(Running run)
    {
        try
        {
            await WaitUntilReadyAsync(run);
            await run.Exited.Task;
            await DrainOutputAsync(run);
            OnExited(run);
        }
        catch (Exception e)
        {
            _logger.LogError(e, "supervising engine {Engine} failed", run.Instance.EngineId);
            KillTree(run);
            run.PendingFailure ??= $"supervisor error: {e.Message}";
            run.Exited.TrySetResult();
            OnExited(run);
        }
    }

    private async Task WaitUntilReadyAsync(Running run)
    {
        var timeout = TimeSpan.FromSeconds(run.Manifest.Requirements.StartupTimeoutSeconds);
        var started = Stopwatch.StartNew();
        while (!run.Exited.Task.IsCompleted && !run.StopRequested)
        {
            if (started.Elapsed > timeout)
            {
                run.PendingFailure = $"not ready after {timeout.TotalSeconds:0.##}s (startup timeout)";
                KillTree(run);
                return;
            }

            try
            {
                var report = await run.Client.HealthAsync(new HealthRequest(), deadline: DateTime.UtcNow + _timings.HealthCallTimeout);
                if (report.State is EngineState.Ready or EngineState.Busy)
                {
                    if (run.Instance.MarkReady())
                    {
                        _logger.LogInformation("engine {Engine} ready after {Elapsed:0.0}s", run.Instance.EngineId, started.Elapsed.TotalSeconds);
                        Raise(EngineEventKind.Ready, run.Instance);
                    }

                    return;
                }

                if (report.State == EngineState.Failed)
                {
                    run.PendingFailure = $"engine reported FAILED: {report.Message}";
                    KillTree(run);
                    return;
                }
            }
            catch (RpcException)
            {
                // socket not there yet
            }

            await Task.WhenAny(run.Exited.Task, Task.Delay(_timings.HealthPoll));
        }
    }

    private static async Task DrainOutputAsync(Running run)
    {
        // Lets the last lines (the reason of a crash) reach the log buffer before we report.
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(2));
        try
        {
            await run.Process.WaitForExitAsync(cts.Token);
        }
        catch (OperationCanceledException)
        {
            // a grandchild still holds the pipe; the lines we have are enough
        }
    }

    private void OnExited(Running run)
    {
        var instance = run.Instance;
        int? code = run.Process.HasExited ? run.Process.ExitCode : null;
        EngineEventKind kind;
        if (run.PendingFailure is { } reason)
        {
            instance.MarkFailed($"{reason}; exit code {code}", code);
            kind = EngineEventKind.Failed;
        }
        else if (run.StopRequested)
        {
            instance.MarkStopped(code);
            kind = EngineEventKind.Exited;
        }
        else
        {
            instance.MarkFailed($"exited unexpectedly with code {code}", code);
            kind = EngineEventKind.Failed;
        }

        _running.TryRemove(instance.Id, out _);
        if (kind == EngineEventKind.Failed)
        {
            _logger.LogWarning(
                "engine {Engine} failed: {Reason}. Last lines:{NewLine}{Lines}",
                instance.EngineId,
                instance.FailureReason,
                Environment.NewLine,
                string.Join(Environment.NewLine, instance.Log.Snapshot().TakeLast(10)));
            _failed.Enqueue(instance);
            while (_failed.Count > MaxKeptFailed && _failed.TryDequeue(out _))
            {
            }
        }
        else
        {
            _logger.LogInformation("engine {Engine} stopped (exit code {Code})", instance.EngineId, code);
        }

        run.Dispose();
        TryDelete(instance.SocketPath);
        Raise(kind, instance);
        run.Done.TrySetResult();
    }

    private void Raise(EngineEventKind kind, EngineInstance instance)
    {
        try
        {
            Events?.Invoke(new EngineEvent(kind, instance));
        }
        catch (Exception e)
        {
            _logger.LogError(e, "handler of engine event {Kind} threw", kind);
        }
    }

    private void OnLine(Running run, string? line, LogLevel fallback)
    {
        if (line is null)
        {
            return;
        }

        run.Instance.Log.Add(line);
        var level = fallback;
        var message = line;
        try
        {
            using var doc = JsonDocument.Parse(line);
            if (doc.RootElement.ValueKind == JsonValueKind.Object && doc.RootElement.TryGetProperty("msg", out var msg))
            {
                message = msg.ToString();
                level = doc.RootElement.TryGetProperty("level", out var l) ? ParseLevel(l.GetString(), fallback) : fallback;
            }
        }
        catch (JsonException)
        {
            // plain text line: logged as is
        }

        using (_logger.BeginScope(new Dictionary<string, object> { ["EngineId"] = run.Instance.EngineId, ["InstanceId"] = run.Instance.Id }))
        {
            _logger.Log(level, "{EngineMessage}", message);
        }
    }

    private static LogLevel ParseLevel(string? level, LogLevel fallback) => level switch
    {
        "trace" => LogLevel.Trace,
        "debug" => LogLevel.Debug,
        "info" => LogLevel.Information,
        "warn" => LogLevel.Warning,
        "error" => LogLevel.Error,
        "critical" => LogLevel.Critical,
        _ => fallback,
    };

    /// <summary>The generated file mapping the model's manifest files to local paths; null when nothing is ready.</summary>
    private async Task<string?> ModelsJsonAsync(EngineManifest manifest, string? modelId, CancellationToken ct)
    {
        if (_models is null)
        {
            return null;
        }

        foreach (var model in manifest.Models.Where(m => modelId is null || m.Id == modelId))
        {
            if (await _models.WriteModelsJsonAsync(manifest.Id, model.Id, ct) is { } path)
            {
                return path;
            }
        }

        return null;
    }

    private ProcessStartInfo BuildStartInfo(EngineManifest manifest, string profile, IReadOnlyList<int> gpus, string socket, Guid instanceId, string? modelsJson, string? modelId)
    {
        var dataDir = Path.GetFullPath(_options.DataDir);
        var modelsDir = string.IsNullOrEmpty(_options.ModelsDir) ? Path.Combine(dataDir, "models") : _options.ModelsDir;
        string Sub(string value) => ManifestPlaceholders.Substitute(value, manifest.EngineDir, modelsDir, dataDir, socket);

        var command = manifest.Runtime.Command.Select(Sub).ToList();
        var args = command.Skip(1).ToList();
        if (!manifest.Runtime.Command.Any(c => c.Contains("{socket}", StringComparison.Ordinal)))
        {
            args.AddRange(["--socket", socket]);
        }

        args.AddRange(["--engine-id", manifest.Id, "--profile", profile]);
        if (manifest.Profiles.TryGetValue(profile, out var engineProfile))
        {
            args.AddRange(engineProfile.Args.Select(Sub));
        }

        var useSetsid = OperatingSystem.IsLinux() && File.Exists(Setsid);
        var psi = new ProcessStartInfo(useSetsid ? Setsid : command[0])
        {
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        if (useSetsid)
        {
            psi.ArgumentList.Add(command[0]);
        }

        foreach (var arg in args)
        {
            psi.ArgumentList.Add(arg);
        }

        var workingDir = manifest.Runtime.WorkingDir is { } wd ? Sub(wd) : manifest.EngineDir;
        if (!string.IsNullOrEmpty(workingDir) && Directory.Exists(workingDir))
        {
            psi.WorkingDirectory = workingDir;
        }

        foreach (var (key, value) in manifest.Runtime.Env)
        {
            psi.Environment[key] = Sub(value);
        }

        psi.Environment["CUDA_VISIBLE_DEVICES"] = string.Join(',', gpus.Select(g => g.ToString(CultureInfo.InvariantCulture)));
        psi.Environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID";
        psi.Environment["SERVEURIA_ENGINE_ID"] = manifest.Id;
        psi.Environment["SERVEURIA_INSTANCE_ID"] = instanceId.ToString("N");
        psi.Environment["SERVEURIA_PROFILE"] = profile;
        if (modelId is { Length: > 0 })
        {
            psi.Environment["SERVEURIA_MODEL_ID"] = modelId;
        }
        psi.Environment["SERVEURIA_SOCKET"] = socket;
        psi.Environment["SERVEURIA_DATA_DIR"] = dataDir;
        psi.Environment["SERVEURIA_MODELS_DIR"] = modelsDir;
        if (modelsJson is not null)
        {
            psi.Environment["SERVEURIA_MODELS_JSON"] = modelsJson;
        }

        // setsid would start fine and only fail later; refuse a missing program up front, as Process.Start does without it.
        if (useSetsid && !ExecutableExists(command[0], psi))
        {
            throw new EngineStartException($"cannot start engine '{manifest.Id}': '{command[0]}' not found");
        }

        return psi;
    }

    private static bool ExecutableExists(string command, ProcessStartInfo psi) =>
        command.Contains('/', StringComparison.Ordinal)
            ? File.Exists(Path.GetFullPath(command, string.IsNullOrEmpty(psi.WorkingDirectory) ? Environment.CurrentDirectory : psi.WorkingDirectory))
            : (psi.Environment.TryGetValue("PATH", out var path) ? path ?? "" : "").Split(':', StringSplitOptions.RemoveEmptyEntries).Any(dir => File.Exists(Path.Combine(dir, command)));

    private string EffectiveSocketDir() =>
        !string.IsNullOrEmpty(_options.SocketDir)
            ? _options.SocketDir
            : OperatingSystem.IsWindows() ? Path.Combine(Path.GetTempPath(), "sia") : "/tmp/serveur-ia";

    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (IOException)
        {
            // best effort: the socket file is recreated with a new name at the next start
        }
    }

    [LibraryImport("libc", EntryPoint = "kill", SetLastError = true)]
    private static partial int Kill(int pid, int signal);

    private sealed class Running : IDisposable
    {
        private readonly GrpcChannel _channel;

        public Running(EngineInstance instance, EngineManifest manifest, Process process)
        {
            Instance = instance;
            Manifest = manifest;
            Process = process;
            _channel = UdsChannelFactory.Create(instance.SocketPath);
            Client = new EngineGrpc.EngineClient(_channel);
        }

        public EngineInstance Instance { get; }

        public EngineManifest Manifest { get; }

        public Process Process { get; }

        public EngineGrpc.EngineClient Client { get; }

        public TaskCompletionSource Exited { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public TaskCompletionSource Done { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public Lock Gate { get; } = new();

        public volatile bool StopRequested;
        public volatile string? PendingFailure;
        public Task? StopTask;
        public Task? MonitorTask;

        public void Dispose()
        {
            _channel.Dispose();
            Process.Dispose();
        }
    }
}

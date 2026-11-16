using ServeurIa.Contracts.Engine.V1;

namespace ServeurIa.Engine.Sdk;

/// <summary>Thread-safe engine state reported by <c>Health</c>. Starts as STARTING; the engine flips it.</summary>
public sealed class EngineStateTracker
{
    private readonly Lock _gate = new();
    private EngineState _state = EngineState.Starting;
    private string _message = "";
    private LoadedModel[] _models = [];
    private GpuUsage[] _gpus = [];

    public EngineState State
    {
        get
        {
            lock (_gate)
            {
                return _state;
            }
        }
    }

    public IReadOnlyList<LoadedModel> Models
    {
        get
        {
            lock (_gate)
            {
                return _models;
            }
        }
    }

    public void SetReady(string message = "") => Set(EngineState.Ready, message);

    public void SetBusy(string message = "") => Set(EngineState.Busy, message);

    public void SetFailed(string message) => Set(EngineState.Failed, message);

    public void SetModels(IEnumerable<LoadedModel> models)
    {
        lock (_gate)
        {
            _models = [.. models];
        }
    }

    public void SetGpus(IEnumerable<GpuUsage> gpus)
    {
        lock (_gate)
        {
            _gpus = [.. gpus];
        }
    }

    public HealthReport ToReport()
    {
        lock (_gate)
        {
            var report = new HealthReport { State = _state, Message = _message };
            report.Gpus.AddRange(_gpus);
            return report;
        }
    }

    private void Set(EngineState state, string message)
    {
        lock (_gate)
        {
            _state = state;
            _message = message;
        }
    }
}

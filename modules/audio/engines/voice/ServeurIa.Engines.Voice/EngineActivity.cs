using ServeurIa.Contracts.Engine.V1;
using ServeurIa.Engine.Sdk;

namespace ServeurIa.Engines.Voice;

/// <summary>Reports BUSY while any request is running and READY otherwise. Never touches STARTING or FAILED.</summary>
public sealed class EngineActivity(EngineStateTracker state)
{
    private readonly Lock _gate = new();
    private int _running;

    public IDisposable Begin()
    {
        lock (_gate)
        {
            _running++;
            if (state.State == EngineState.Ready)
            {
                state.SetBusy();
            }
        }

        return new Scope(this);
    }

    private void End()
    {
        lock (_gate)
        {
            if (--_running == 0 && state.State == EngineState.Busy)
            {
                state.SetReady();
            }
        }
    }

    private sealed class Scope(EngineActivity owner) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
            {
                owner.End();
            }
        }
    }
}

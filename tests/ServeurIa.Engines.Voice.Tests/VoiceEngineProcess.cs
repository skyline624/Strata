using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net.Sockets;
using Grpc.Net.Client;
using ServeurIa.Contracts.Engine.V1;
using AudioGrpc = ServeurIa.Contracts.Audio.V1.Audio;
using EngineGrpc = ServeurIa.Contracts.Engine.V1.Engine;

namespace ServeurIa.Engines.Voice.Tests;

/// <summary>Runs the real voice engine as a child process and talks to it over a Unix socket, like the Brain does.</summary>
public sealed class VoiceEngineProcess : IAsyncDisposable
{
    private readonly Process _process;
    private readonly GrpcChannel _channel;
    private readonly ConcurrentQueue<string> _output = new();

    private VoiceEngineProcess(Process process, string socket)
    {
        _process = process;
        Socket = socket;
        _process.OutputDataReceived += (_, e) => Keep(e.Data);
        _process.ErrorDataReceived += (_, e) => Keep(e.Data);
        _process.BeginOutputReadLine();
        _process.BeginErrorReadLine();

        var handler = new SocketsHttpHandler
        {
            ConnectCallback = async (_, ct) =>
            {
                var s = new Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
                try
                {
                    await s.ConnectAsync(new UnixDomainSocketEndPoint(socket), ct);
                    return new NetworkStream(s, ownsSocket: true);
                }
                catch
                {
                    s.Dispose();
                    throw;
                }
            },
        };
        _channel = GrpcChannel.ForAddress("http://localhost", new GrpcChannelOptions { HttpHandler = handler });
        Engine = new EngineGrpc.EngineClient(_channel);
        Audio = new AudioGrpc.AudioClient(_channel);
    }

    public string Socket { get; }

    public EngineGrpc.EngineClient Engine { get; }

    public AudioGrpc.AudioClient Audio { get; }

    public string Output => string.Join('\n', _output);

    public static VoiceEngineProcess Start(IReadOnlyDictionary<string, string> env)
    {
        var socket = Path.Combine(Path.GetTempPath(), $"ve{Guid.NewGuid():N}"[..14] + ".sock");
        var psi = new ProcessStartInfo("dotnet")
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        psi.ArgumentList.Add(Models.EngineDll);
        psi.ArgumentList.Add("--socket");
        psi.ArgumentList.Add(socket);
        psi.ArgumentList.Add("--engine-id");
        psi.ArgumentList.Add("voice-1");
        foreach (var (k, v) in env)
        {
            psi.Environment[k] = v;
        }

        return new VoiceEngineProcess(Process.Start(psi)!, socket);
    }

    /// <summary>Polls Health until the engine reports <paramref name="state"/>; returns the last report on FAILED.</summary>
    public async Task<HealthReport> WaitForAsync(EngineState state, TimeSpan timeout)
    {
        using var cts = new CancellationTokenSource(timeout);
        while (true)
        {
            try
            {
                var report = await Engine.HealthAsync(new HealthRequest(), cancellationToken: cts.Token);
                if (report.State == state || report.State == EngineState.Failed)
                {
                    return report;
                }
            }
            catch (Grpc.Core.RpcException)
            {
                // socket not up yet
            }

            await Task.Delay(100, cts.Token);
        }
    }

    public async ValueTask DisposeAsync()
    {
        _channel.Dispose();
        if (!_process.HasExited)
        {
            _process.Kill(entireProcessTree: true);
            await _process.WaitForExitAsync();
        }

        _process.Dispose();
        File.Delete(Socket);
    }

    private void Keep(string? line)
    {
        if (line is not null)
        {
            _output.Enqueue(line);
        }
    }
}

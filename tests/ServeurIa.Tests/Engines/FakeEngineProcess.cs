using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net.Sockets;
using Grpc.Net.Client;
using ServeurIa.Contracts.Audio.V1;
using ServeurIa.Contracts.Engine.V1;
using ServeurIa.Contracts.Llm.V1;
using AudioGrpc = ServeurIa.Contracts.Audio.V1.Audio;
using EngineGrpc = ServeurIa.Contracts.Engine.V1.Engine;
using LlmGrpc = ServeurIa.Contracts.Llm.V1.Llm;

namespace ServeurIa.Tests.Engines;

/// <summary>Runs the real FakeEngine as a child process and talks to it over a Unix socket.</summary>
public sealed class FakeEngineProcess : IAsyncDisposable
{
    private readonly Process _process;
    private readonly GrpcChannel _channel;
    private readonly ConcurrentQueue<string> _stdout = new();

    private FakeEngineProcess(Process process, string socket)
    {
        _process = process;
        Socket = socket;
        _process.OutputDataReceived += (_, e) =>
        {
            if (e.Data is not null)
            {
                _stdout.Enqueue(e.Data);
            }
        };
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
        Llm = new LlmGrpc.LlmClient(_channel);
        Audio = new AudioGrpc.AudioClient(_channel);
    }

    public string Socket { get; }

    public EngineGrpc.EngineClient Engine { get; }

    public LlmGrpc.LlmClient Llm { get; }

    public AudioGrpc.AudioClient Audio { get; }

    public Process Process => _process;

    public IReadOnlyCollection<string> StdoutLines => _stdout;

    /// <summary>Directory of the FakeEngine sources (tests/ServeurIa.FakeEngine).</summary>
    public static string SourceDir => Path.Combine(TestsDir.FullName, "ServeurIa.FakeEngine");

    private static DirectoryInfo TestsDir
    {
        get
        {
            // .../tests/ServeurIa.Tests/bin/<config>/<tfm>/
            var tfm = new DirectoryInfo(AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar));
            return tfm.Parent!.Parent!.Parent!.Parent!;
        }
    }

    private static string Dll
    {
        get
        {
            var tfm = new DirectoryInfo(AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar));
            return Path.Combine(SourceDir, "bin", tfm.Parent!.Name, tfm.Name, "ServeurIa.FakeEngine.dll");
        }
    }

    public static FakeEngineProcess Start(
        IDictionary<string, string>? env = null,
        bool withSocketArg = true,
        string? socket = null)
    {
        socket ??= Path.Combine(Path.GetTempPath(), $"fe{Guid.NewGuid():N}"[..14] + ".sock");
        var psi = new ProcessStartInfo("dotnet")
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        psi.ArgumentList.Add(Dll);
        if (withSocketArg)
        {
            psi.ArgumentList.Add("--socket");
            psi.ArgumentList.Add(socket);
        }

        psi.ArgumentList.Add("--engine-id");
        psi.ArgumentList.Add("fake-1");
        psi.ArgumentList.Add("--profile");
        psi.ArgumentList.Add("normal");
        foreach (var (k, v) in env ?? new Dictionary<string, string>())
        {
            psi.Environment[k] = v;
        }

        return new FakeEngineProcess(Process.Start(psi)!, socket);
    }

    /// <summary>Polls Health until the engine answers with <paramref name="state"/>.</summary>
    public async Task<HealthReport> WaitForStateAsync(EngineState state, TimeSpan? timeout = null)
    {
        using var cts = new CancellationTokenSource(timeout ?? TimeSpan.FromSeconds(30));
        while (true)
        {
            try
            {
                var report = await Engine.HealthAsync(new HealthRequest(), cancellationToken: cts.Token);
                if (report.State == state)
                {
                    return report;
                }
            }
            catch (Grpc.Core.RpcException)
            {
                // socket not up yet
            }

            await Task.Delay(50, cts.Token);
        }
    }

    public async Task<bool> WaitForExitAsync(TimeSpan timeout)
    {
        using var cts = new CancellationTokenSource(timeout);
        try
        {
            await _process.WaitForExitAsync(cts.Token);
            return true;
        }
        catch (OperationCanceledException)
        {
            return false;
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
}

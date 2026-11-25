using System.Net;
using System.Net.Sockets;

namespace ServeurIa.Tests.Search;

/// <summary>
/// A SOCKS5 proxy on loopback. It answers the handshake (no auth, hostname target) and tunnels the connection to the local
/// FakeWeb server: the .onion name it receives is not resolved, exactly like Tor's network does not know the local server. The
/// requested target port is ignored: the loopback server lives on whichever port the test picked.
/// </summary>
internal sealed class FakeSocks5 : IAsyncDisposable
{
    private readonly TcpListener _listener;
    private readonly List<Task> _tasks = [];
    private readonly CancellationTokenSource _stop = new();

    private FakeSocks5(TcpListener listener, int targetPort)
    {
        _listener = listener;
        TargetPort = targetPort;
        Port = ((IPEndPoint)listener.LocalEndpoint!).Port;
        _loop = LoopAsync();
    }

    public int Port { get; }

    /// <summary>The port the proxy tunnels to. Settable late: the FakeWeb server lives on a port known only after the brain started.</summary>
    public int TargetPort { get; set; }

    public string Uri => $"socks5h://127.0.0.1:{Port}";

    public static FakeSocks5 Start(int targetPort = 0)
    {
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return new FakeSocks5(listener, targetPort);
    }

    private readonly Task _loop;

    private async Task LoopAsync()
    {
        while (!_stop.IsCancellationRequested)
        {
            TcpClient? client;
            try
            {
                client = await _listener.AcceptTcpClientAsync();
            }
            catch
            {
                return;
            }

            _tasks.Add(Task.Run(() => HandleAsync(client)));
        }
    }

    private async Task HandleAsync(TcpClient client)
    {
        try
        {
            using var stream = client.GetStream();
            if (!await HandshakeAsync(stream))
            {
                return;
            }

            using var target = new TcpClient();
            await target.ConnectAsync(IPAddress.Loopback, TargetPort);
            using var targetStream = target.GetStream();
            var opened = PipeAsync(stream, targetStream);
            var closed = PipeAsync(targetStream, stream);
            await Task.WhenAny(opened, closed);
            try { stream.Close(); } catch { /* idempotent */ }
            try { targetStream.Close(); } catch { /* idempotent */ }
            await Task.WhenAll(opened, closed);
        }
        catch
        {
            // The client went away midway: nothing to clean up, the streams die with the task.
        }
        finally
        {
            client.Dispose();
        }
    }

    private async Task<bool> HandshakeAsync(NetworkStream stream)
    {
        var greeting = await ReadAsync(stream, 2);
        if (greeting is null)
        {
            return false;
        }

        if (greeting[0] != 0x05)
        {
            return false;
        }

        var methods = await ReadAsync(stream, greeting[1]);
        if (methods is null)
        {
            return false;
        }

        await stream.WriteAsync(new byte[] { 0x05, 0x00 });
        var header = await ReadAsync(stream, 4);
        if (header is null || header[0] != 0x05 || header[1] != 0x01)
        {
            return false;
        }

        switch (header[3])
        {
            case 0x01:
                await ReadAsync(stream, 4);
                break;
            case 0x04:
                await ReadAsync(stream, 16);
                break;
            case 0x03:
                var length = await ReadAsync(stream, 1);
                if (length is null)
                {
                    return false;
                }

                await ReadAsync(stream, length[0]);
                break;
            default:
                return false;
        }

        await ReadAsync(stream, 2); // port

        // Reply: success, 127.0.0.1:forced port. The client does not read the address.
        await stream.WriteAsync(new byte[] { 0x05, 0x00, 0x00, 0x01, 127, 0, 0, 1, 0, 80 });
        return true;
    }

    private static async Task<byte[]?> ReadAsync(NetworkStream stream, int count)
    {
        var buffer = new byte[count];
        var read = 0;
        while (read < count)
        {
            var n = await stream.ReadAsync(buffer.AsMemory(read, count - read));
            if (n == 0)
            {
                return null;
            }

            read += n;
        }

        return buffer;
    }

    private static async Task PipeAsync(NetworkStream from, NetworkStream to)
    {
        try
        {
            var chunk = new byte[81920];
            int read;
            while ((read = await from.ReadAsync(chunk)) > 0)
            {
                await to.WriteAsync(chunk.AsMemory(0, read));
            }
        }
        catch
        {
            // Either side went away; the other pipe is closed by the owner.
        }
    }

    public async ValueTask DisposeAsync()
    {
        _stop.Cancel();
        _listener.Stop();
        try
        {
            await _loop;
        }
        catch
        {
            // stopped by cancellation
        }

        foreach (var task in _tasks)
        {
            try
            {
                await task;
            }
            catch
            {
                // the pipeline ended with the socket
            }
        }

        _stop.Dispose();
    }
}

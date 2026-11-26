using System.Net.Sockets;
using System.Text;
using ServeurIa.Core.Engines;

namespace ServeurIa.Infrastructure.Engines;

public interface IEngineStandby
{
    Task SetSleepingAsync(EngineInstance instance, bool sleeping);
}

/// <summary>Controls only the private memory endpoint of an engine process.</summary>
internal sealed class UnixEngineStandby : IEngineStandby
{
    public async Task SetSleepingAsync(EngineInstance instance, bool sleeping)
    {
        using var deadline = new CancellationTokenSource(TimeSpan.FromMinutes(2));
        using var socket = new Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        await socket.ConnectAsync(new UnixDomainSocketEndPoint(instance.SocketPath + ".memory"), deadline.Token);
        await using var stream = new NetworkStream(socket);
        await stream.WriteAsync(Encoding.ASCII.GetBytes(sleeping ? "sleep\n" : "wake\n"), deadline.Token);
        using var reader = new StreamReader(stream, Encoding.ASCII, leaveOpen: true);
        if (await reader.ReadLineAsync(deadline.Token) != "OK")
        {
            throw new IOException("The engine did not complete the standby transition.");
        }
    }
}

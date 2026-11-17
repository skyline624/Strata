using System.Net;
using System.Net.Sockets;
using System.Text;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Logging.Abstractions;
using ServeurIa.Infrastructure.Web;
using ServeurIa.Modules.Search.Browser;

namespace ServeurIa.Tests.Search;

/// <summary>
/// The only way out of the browser: what its proxy forwards and what it refuses, with raw sockets like a browser would use.
/// </summary>
public sealed class ForwardProxyTests : IAsyncLifetime, IDisposable
{
    private FakeWeb _web = null!;
    private SafeFetcher _fetcher = null!;
    private ForwardProxy _proxy = null!;

    public async Task InitializeAsync()
    {
        _web = await FakeWeb.StartAsync();
        _fetcher = new SafeFetcher(FakeWeb.Options(), FakeWeb.Open);
        _proxy = new ForwardProxy(_fetcher, NullLogger.Instance);
        _proxy.Start(IPAddress.Loopback, 0);
    }

    public async Task DisposeAsync() => await _web.DisposeAsync();

    public void Dispose()
    {
        _proxy?.Dispose();
        _fetcher?.Dispose();
    }

    private async Task<(TcpClient Client, NetworkStream Stream)> OpenAsync()
    {
        var client = new TcpClient();
        await client.ConnectAsync(IPAddress.Loopback, _proxy.Port);
        return (client, client.GetStream());
    }

    private static async Task<string> ReadHeadAsync(NetworkStream stream)
    {
        var text = new StringBuilder();
        var one = new byte[1];
        using var limit = new CancellationTokenSource(TimeSpan.FromSeconds(10));
        while (!text.ToString().EndsWith("\r\n\r\n", StringComparison.Ordinal))
        {
            if (await stream.ReadAsync(one, limit.Token) == 0)
            {
                break;
            }

            text.Append((char)one[0]);
        }

        return text.ToString();
    }

    private static async Task<string> ReadAllAsync(NetworkStream stream)
    {
        using var limit = new CancellationTokenSource(TimeSpan.FromSeconds(10));
        using var buffer = new MemoryStream();
        await stream.CopyToAsync(buffer, limit.Token);
        return Encoding.UTF8.GetString(buffer.ToArray());
    }

    private async Task<string> StatusLineAsync(string request)
    {
        var (client, stream) = await OpenAsync();
        using (client)
        {
            await stream.WriteAsync(Encoding.ASCII.GetBytes(request));
            return (await ReadAllAsync(stream)).Split("\r\n")[0];
        }
    }

    [Fact]
    public async Task ConnectToAPublicAddressOpensATunnelBothWays()
    {
        // The "public" site is an echo server on loopback, which the test policy lets through.
        using var echo = new TcpListener(IPAddress.Loopback, 0);
        echo.Start();
        var echoTask = Task.Run(async () =>
        {
            using var peer = await echo.AcceptTcpClientAsync();
            var buffer = new byte[64];
            var read = await peer.GetStream().ReadAsync(buffer);
            await peer.GetStream().WriteAsync(Encoding.ASCII.GetBytes("echo:" + Encoding.ASCII.GetString(buffer, 0, read)));
        });
        var port = ((IPEndPoint)echo.LocalEndpoint).Port;
        var (client, stream) = await OpenAsync();
        using (client)
        {
            await stream.WriteAsync(Encoding.ASCII.GetBytes($"CONNECT 127.0.0.1:{port} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n"));

            var head = await ReadHeadAsync(stream);
            await stream.WriteAsync("hello"u8.ToArray());
            var buffer = new byte[64];
            var read = await stream.ReadAsync(buffer);

            Assert.StartsWith("HTTP/1.1 200", head, StringComparison.Ordinal);
            Assert.Equal("echo:hello", Encoding.ASCII.GetString(buffer, 0, read));
        }

        await echoTask;
    }

    [Theory]
    [InlineData("10.0.0.1:443")]
    [InlineData("192.168.1.33:80")]
    [InlineData("169.254.169.254:80")]
    [InlineData("[::1]:443")]
    [InlineData("[::ffff:10.0.0.1]:443")]
    [InlineData("100.64.0.1:443")]
    public async Task ConnectToAPrivateAddressIsForbidden(string target)
    {
        var status = await StatusLineAsync($"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n");

        Assert.StartsWith("HTTP/1.1 403", status, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ConnectIsForbiddenToLoopbackNamesWithTheProductionPolicyAndToOtherPorts()
    {
        using var strict = new SafeFetcher(new SafeFetcherOptions());
        using var strictProxy = new ForwardProxy(strict, NullLogger.Instance);
        strictProxy.Start(IPAddress.Loopback, 0);

        foreach (var target in new[] { $"127.0.0.1:{_web.Port}", "localhost:80", "example.com:22", "example.com:6379", "example.com:8080" })
        {
            using var client = new TcpClient();
            await client.ConnectAsync(IPAddress.Loopback, strictProxy.Port);
            await client.GetStream().WriteAsync(Encoding.ASCII.GetBytes($"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n"));

            Assert.StartsWith("HTTP/1.1 403", (await ReadAllAsync(client.GetStream())).Split("\r\n")[0], StringComparison.Ordinal);
        }

        Assert.Empty(_web.Requests);
    }

    [Fact]
    public async Task ANameThatResolvesToAPrivateAddressIsForbiddenAtConnectTime()
    {
        var resolver = new FixedResolver(IPAddress.Parse("10.5.5.5"));
        using var fetcher = new SafeFetcher(new SafeFetcherOptions(), IpPolicy.Public, resolver);
        using var proxy = new ForwardProxy(fetcher, NullLogger.Instance);
        proxy.Start(IPAddress.Loopback, 0);
        using var client = new TcpClient();
        await client.ConnectAsync(IPAddress.Loopback, proxy.Port);

        await client.GetStream().WriteAsync("CONNECT intranet.example:443 HTTP/1.1\r\n\r\n"u8.ToArray());

        Assert.StartsWith("HTTP/1.1 403", (await ReadAllAsync(client.GetStream())).Split("\r\n")[0], StringComparison.Ordinal);
    }

    [Fact]
    public async Task PlainHttpIsForwardedInOriginFormWithoutProxyHeaders()
    {
        _web.Text("/hello", "hello from the site");
        var (client, stream) = await OpenAsync();
        using (client)
        {
            await stream.WriteAsync(Encoding.ASCII.GetBytes(
                $"GET {_web.Base}/hello?x=1 HTTP/1.1\r\nHost: 127.0.0.1:{_web.Port}\r\nProxy-Connection: keep-alive\r\nProxy-Authorization: Basic abc\r\nAccept: */*\r\n\r\n"));

            var response = await ReadAllAsync(stream);

            Assert.StartsWith("HTTP/1.1 200", response, StringComparison.Ordinal);
            Assert.Contains("hello from the site", response, StringComparison.Ordinal);
        }

        Assert.Equal("/hello?x=1", Assert.Single(_web.Requests));
        var headers = Assert.Single(_web.Seen);
        Assert.DoesNotContain("proxy-connection", headers.Keys);
        Assert.DoesNotContain("proxy-authorization", headers.Keys);
        Assert.Equal("*/*", headers["accept"]);
    }

    [Theory]
    [InlineData("GET http://10.0.0.1/admin HTTP/1.1\r\nHost: 10.0.0.1\r\n\r\n", "403")]
    [InlineData("GET http://169.254.169.254/latest/meta-data/ HTTP/1.1\r\nHost: 169.254.169.254\r\n\r\n", "403")]
    [InlineData("GET /relative HTTP/1.1\r\nHost: example.com\r\n\r\n", "403")]
    [InlineData("GET ftp://example.com/file HTTP/1.1\r\n\r\n", "403")]
    [InlineData("GET http://user:pw@127.0.0.1/ HTTP/1.1\r\n\r\n", "403")]
    [InlineData("NONSENSE\r\n\r\n", "400")]
    public async Task PlainRequestsToPrivateTargetsOrInOtherFormsAreRefused(string request, string status)
    {
        Assert.StartsWith($"HTTP/1.1 {status}", await StatusLineAsync(request), StringComparison.Ordinal);
    }

    [Fact]
    public async Task APostBodyIsForwarded()
    {
        string? received = null;
        _web.Route("/post", async c =>
        {
            using var reader = new StreamReader(c.Request.Body);
            received = $"{c.Request.Method}:{await reader.ReadToEndAsync()}";
            c.Response.ContentType = "text/plain";
            await c.Response.WriteAsync("done");
        });
        var (client, stream) = await OpenAsync();
        using (client)
        {
            await stream.WriteAsync(Encoding.ASCII.GetBytes($"POST {_web.Base}/post HTTP/1.1\r\nHost: 127.0.0.1:{_web.Port}\r\nContent-Length: 7\r\nContent-Type: text/plain\r\n\r\npayload"));

            var response = await ReadAllAsync(stream);

            Assert.Contains("done", response, StringComparison.Ordinal);
        }

        Assert.Equal("POST:payload", received);
    }

    private sealed class FixedResolver(IPAddress address) : IHostResolver
    {
        public Task<IPAddress[]> ResolveAsync(string host, CancellationToken ct) => Task.FromResult(new[] { address });
    }
}

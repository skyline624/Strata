using System.Net;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using Microsoft.AspNetCore.Builder;
using Microsoft.Extensions.Configuration;
using ServeurIa.Brain.Hosting;

namespace ServeurIa.Tests.Brain;

public sealed class TlsCertificatesTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("sia-tls-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    [Fact]
    public void ASelfSignedCertificateIsCreatedOnceAndReusedWithItsNames()
    {
        using var first = TlsCertificates.Load(null, null, _dir, ["sia.lan", "192.168.1.20"]);
        using var second = TlsCertificates.Load(null, null, _dir, []);

        Assert.Equal(first.Thumbprint, second.Thumbprint);
        Assert.True(first.HasPrivateKey);
        Assert.True(File.Exists(Path.Combine(_dir, "tls", "cert.pem")));
        var names = first.Extensions.OfType<X509SubjectAlternativeNameExtension>().Single();
        Assert.Contains("sia.lan", names.EnumerateDnsNames());
        Assert.Contains("localhost", names.EnumerateDnsNames());
        Assert.Contains(IPAddress.Parse("192.168.1.20"), names.EnumerateIPAddresses());
        Assert.Contains(IPAddress.Loopback, names.EnumerateIPAddresses());
    }

    [Fact]
    public void ACertificateCloseToExpiryIsReplaced()
    {
        using var first = TlsCertificates.Load(null, null, _dir, []);

        using var renewed = TlsCertificates.Load(null, null, _dir, [], new FixedTime(first.NotAfter.AddDays(-10)));

        Assert.NotEqual(first.Thumbprint, renewed.Thumbprint);
    }

    [Fact]
    public void AProvidedCertificateWinsOverTheSelfSignedOne()
    {
        using var key = ECDsa.Create(ECCurve.NamedCurves.nistP256);
        var request = new CertificateRequest("CN=mine", key, HashAlgorithmName.SHA256);
        using var mine = request.CreateSelfSigned(DateTimeOffset.UtcNow.AddDays(-1), DateTimeOffset.UtcNow.AddDays(30));
        var certFile = Path.Combine(_dir, "mine.pem");
        var keyFile = Path.Combine(_dir, "mine.key");
        File.WriteAllText(certFile, mine.ExportCertificatePem());
        File.WriteAllText(keyFile, key.ExportPkcs8PrivateKeyPem());

        using var loaded = TlsCertificates.Load(certFile, keyFile, _dir, []);

        Assert.Equal(mine.Thumbprint, loaded.Thumbprint);
        Assert.True(loaded.HasPrivateKey);
        Assert.False(Directory.Exists(Path.Combine(_dir, "tls")));
    }

    [Fact]
    public async Task KestrelServesTheConfiguredHttpsAndHttpPorts()
    {
        var https = FreePort();
        var http = FreePort();
        var builder = WebApplication.CreateSlimBuilder();
        builder.Configuration.AddInMemoryCollection(new Dictionary<string, string?>
        {
            ["DataDir"] = _dir,
            ["HttpsPort"] = https.ToString(System.Globalization.CultureInfo.InvariantCulture),
            ["HttpPort"] = http.ToString(System.Globalization.CultureInfo.InvariantCulture),
        });
        builder.ConfigureListeners();
        await using var app = builder.Build();
        app.MapGet("/ping", () => "pong");
        await app.StartAsync();
        using var client = new HttpClient(new HttpClientHandler { ServerCertificateCustomValidationCallback = (_, _, _, _) => true });

        Assert.Equal("pong", await client.GetStringAsync($"https://localhost:{https}/ping"));
        Assert.Equal("pong", await client.GetStringAsync($"http://localhost:{http}/ping"));
    }

    private static int FreePort()
    {
        using var listener = new System.Net.Sockets.TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        return ((IPEndPoint)listener.LocalEndpoint).Port;
    }

    private sealed class FixedTime(DateTimeOffset now) : TimeProvider
    {
        public override DateTimeOffset GetUtcNow() => now;
    }
}

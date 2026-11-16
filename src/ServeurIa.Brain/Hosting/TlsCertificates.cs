using System.Net;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;

namespace ServeurIa.Brain.Hosting;

/// <summary>The certificate Kestrel serves: the one the operator provides, or a self-signed one kept in <c>{DataDir}/tls</c>.</summary>
public static class TlsCertificates
{
    private static readonly TimeSpan RenewBefore = TimeSpan.FromDays(30);

    /// <param name="certFile">PEM certificate (with the key too when <paramref name="keyFile"/> is null) or a PKCS#12 file without password.</param>
    /// <param name="keyFile">PEM private key of <paramref name="certFile"/>.</param>
    /// <param name="dataDir">Where the self-signed certificate is kept when none is provided.</param>
    /// <param name="extraHosts">Names or addresses added to the self-signed certificate, besides localhost and the machine name.</param>
    public static X509Certificate2 Load(string? certFile, string? keyFile, string dataDir, IEnumerable<string> extraHosts, TimeProvider? time = null)
    {
        if (!string.IsNullOrWhiteSpace(certFile))
        {
            return LoadProvided(certFile, keyFile);
        }

        time ??= TimeProvider.System;
        var dir = Path.Combine(dataDir, "tls");
        var certPath = Path.Combine(dir, "cert.pem");
        var keyPath = Path.Combine(dir, "key.pem");
        if (File.Exists(certPath) && File.Exists(keyPath))
        {
            var existing = Pem(certPath, keyPath);
            if (existing.NotAfter.ToUniversalTime() - time.GetUtcNow() > RenewBefore)
            {
                return existing;
            }

            existing.Dispose();
        }

        Directory.CreateDirectory(dir);
        using var generated = SelfSigned(extraHosts, time.GetUtcNow());
        File.WriteAllText(certPath, generated.ExportCertificatePem());
        File.WriteAllText(keyPath, generated.GetECDsaPrivateKey()!.ExportPkcs8PrivateKeyPem());
        if (!OperatingSystem.IsWindows())
        {
            File.SetUnixFileMode(keyPath, UnixFileMode.UserRead | UnixFileMode.UserWrite);
        }

        return Pem(certPath, keyPath);
    }

    private static X509Certificate2 LoadProvided(string certFile, string? keyFile) =>
        certFile.EndsWith(".pfx", StringComparison.OrdinalIgnoreCase) || certFile.EndsWith(".p12", StringComparison.OrdinalIgnoreCase)
            ? X509CertificateLoader.LoadPkcs12FromFile(certFile, null)
            : Pem(certFile, string.IsNullOrWhiteSpace(keyFile) ? null : keyFile);

    // Re-exported as PKCS#12 so the private key is usable by Kestrel on every platform.
    private static X509Certificate2 Pem(string certFile, string? keyFile)
    {
        using var pem = X509Certificate2.CreateFromPemFile(certFile, keyFile);
        return X509CertificateLoader.LoadPkcs12(pem.Export(X509ContentType.Pfx), null);
    }

    private static X509Certificate2 SelfSigned(IEnumerable<string> extraHosts, DateTimeOffset now)
    {
        using var key = ECDsa.Create(ECCurve.NamedCurves.nistP256);
        var request = new CertificateRequest("CN=serveur-ia", key, HashAlgorithmName.SHA256);
        var names = new SubjectAlternativeNameBuilder();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var host in new[] { "localhost", Environment.MachineName, "127.0.0.1", "::1" }.Concat(extraHosts))
        {
            var name = host.Trim();
            if (name.Length == 0 || !seen.Add(name))
            {
                continue;
            }

            if (IPAddress.TryParse(name, out var address))
            {
                names.AddIpAddress(address);
            }
            else
            {
                names.AddDnsName(name);
            }
        }

        request.CertificateExtensions.Add(names.Build());
        request.CertificateExtensions.Add(new X509BasicConstraintsExtension(false, false, 0, true));
        request.CertificateExtensions.Add(new X509KeyUsageExtension(X509KeyUsageFlags.DigitalSignature, true));
        request.CertificateExtensions.Add(new X509EnhancedKeyUsageExtension([new Oid("1.3.6.1.5.5.7.3.1")], false));
        return request.CreateSelfSigned(now.AddDays(-1), now.AddDays(825));
    }
}

using System.Diagnostics;
using System.Globalization;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace ServeurIa.Infrastructure.Hosting;

/// <summary>Keeps a module's isolated native engine alive while the Studio runs. The socket closes on process death as well as normal shutdown.</summary>
public sealed class ModuleWorker(string name, int port, int proxyPort, ILogger<ModuleWorker> logger) : BackgroundService
{
    public static void Register(IServiceCollection services, string name, int port, int proxyPort = 0) =>
        services.AddSingleton<IHostedService>(sp => new ModuleWorker(name, port, proxyPort, sp.GetRequiredService<ILogger<ModuleWorker>>()));

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        while (!stoppingToken.IsCancellationRequested)
        {
            var start = new ProcessStartInfo("/usr/bin/python3") { UseShellExecute = false, RedirectStandardInput = true };
            start.Environment.Clear();
            start.ArgumentList.Add("/opt/serveur-ia/app/module-workers/client.py");
            start.ArgumentList.Add(name);
            start.ArgumentList.Add(port.ToString(CultureInfo.InvariantCulture));
            start.ArgumentList.Add(proxyPort.ToString(CultureInfo.InvariantCulture));
            try
            {
                using var child = Process.Start(start) ?? throw new InvalidOperationException("Could not launch module transport.");
                using var stop = stoppingToken.Register(child.StandardInput.Close);
                await child.WaitForExitAsync(CancellationToken.None);
                if (!stoppingToken.IsCancellationRequested)
                    logger.LogWarning("Module engine {Engine} disconnected, reconnecting", name);
            }
            catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or IOException or InvalidOperationException)
            {
                logger.LogError(ex, "Could not connect module engine {Engine}", name);
            }

            await Task.Delay(TimeSpan.FromSeconds(5), stoppingToken);
        }
    }
}

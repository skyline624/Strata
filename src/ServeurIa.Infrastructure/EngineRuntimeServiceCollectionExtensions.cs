using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Hosting;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Hosting;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Engines;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Infrastructure.Profiles;
using ServeurIa.Infrastructure.Scheduling;
using ServeurIa.Infrastructure.Tasks;

namespace ServeurIa.Infrastructure;

public static class EngineRuntimeServiceCollectionExtensions
{
    /// <summary>
    /// Host probe, engine catalog and supervisor, scheduler, profiles. Needs an <see cref="Core.Settings.ISettingsStore"/>
    /// registered as a singleton by the caller. Register another <see cref="IHostProbe"/> before this call to simulate a host.
    /// </summary>
    public static IServiceCollection AddEngineRuntime(this IServiceCollection services, IConfiguration configuration)
    {
        services.AddBrainOptions();
        services.TryAddSingleton(TimeProvider.System);
        services.TryAddSingleton<IHostProbe, HostProbe>();
        services.AddEngineCatalog();
        services.AddTasks();
        services.AddHttpClient(EngineInstaller.HttpClientName, c => c.Timeout = Timeout.InfiniteTimeSpan);
        services.TryAddSingleton<IInstallCommandRunner, ProcessCommandRunner>();
        services.TryAddSingleton<IEngineInstaller, EngineInstaller>();
        services.TryAddSingleton<EngineSupervisor>();
        services.TryAddSingleton<IEngineSupervisor>(sp => sp.GetRequiredService<EngineSupervisor>());
        services.TryAddSingleton<IProfileService, ProfileService>();
        services.TryAddSingleton<Scheduler>();
        services.TryAddSingleton<IScheduler>(sp => sp.GetRequiredService<Scheduler>());
        services.TryAddSingleton<ProfileActivator>();
        services.AddHostedService<EngineRuntimeStarter>();
        return services;
    }

    /// <summary>One catalog instance, reachable as both the interface and the concrete type (for manifest problems).</summary>
    public static IServiceCollection AddEngineCatalog(this IServiceCollection services)
    {
        services.TryAddSingleton<DirectoryEngineCatalog>();
        services.TryAddSingleton<IEngineCatalog>(sp => sp.GetRequiredService<DirectoryEngineCatalog>());
        return services;
    }

    /// <summary>Builds the scheduler at startup so it enforces the profile from the first second and stops engines at shutdown.</summary>
    private sealed class EngineRuntimeStarter(IScheduler scheduler) : IHostedService
    {
        public Task StartAsync(CancellationToken cancellationToken)
        {
            _ = scheduler.Snapshot;
            return Task.CompletedTask;
        }

        public Task StopAsync(CancellationToken cancellationToken) => Task.CompletedTask;
    }
}

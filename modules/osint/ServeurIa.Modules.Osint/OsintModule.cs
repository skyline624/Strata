using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Modules;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Osint.Domain;

namespace ServeurIa.Modules.Osint;

/// <summary>Where SpiderFoot is and how often its scans are looked at. Section <c>Osint</c> (env <c>SERVEURIA_Osint__SpiderFootUrl</c>).</summary>
public sealed class OsintOptions
{
    /// <summary>Base URL of SpiderFoot on the internal network, e.g. <c>http://spiderfoot:5001</c>. Empty: the module cannot scan.</summary>
    public string? SpiderFootUrl { get; set; }

    public string? ExtractorUrl { get; set; }
    public string? IndexUrl { get; set; }
    public string? IndexKey { get; set; }

    public bool PublicDomainOnly { get; set; }

    public int PollMilliseconds { get; set; } = 5_000;
}

/// <summary>
/// OSINT: scans of a domain, an IP address, a network block, an AS, and (administrators only, with guardrails) of a natural person, run by
/// SpiderFoot as a companion service. The design and the guardrails are in <c>docs/modules/osint.md</c>.
/// </summary>
public sealed class OsintModule : IBrainModule
{
    public const string ModuleId = "osint";

    public string Id => ModuleId;

    public void AddServices(IServiceCollection services, IConfiguration configuration)
    {
        services.Configure<OsintOptions>(configuration.GetSection("Osint"));
        if (configuration.GetValue<bool>("Osint:NativeDocuments"))
        {
            Infrastructure.Hosting.ModuleWorker.Register(services, "crawl4ai", 11235);
            Infrastructure.Hosting.ModuleWorker.Register(services, "qdrant", 16333);
        }
        if (configuration.GetValue<bool>("Osint:NativeSpiderFoot"))
            Infrastructure.Hosting.ModuleWorker.Register(services, "spiderfoot", 15001);
        services.AddSingleton<IModelContributor, OsintModelContributor>();
        services.AddHttpClient(SpiderFootClient.HttpClientName, (sp, client) =>
        {
            var url = configuration["Osint:SpiderFootUrl"];
            if (!string.IsNullOrWhiteSpace(url))
            {
                client.BaseAddress = new Uri(url.TrimEnd('/') + "/");
            }

            client.Timeout = TimeSpan.FromSeconds(90);
        });
        services.AddSingleton<SpiderFootClient>();
        services.TryAddSingleton<IOsintResolver, SystemResolver>();
        services.AddSingleton<OsintService>();
        services.AddHttpClient(nameof(OsintDocuments), client => client.Timeout = TimeSpan.FromSeconds(20));
        services.AddSingleton<OsintDocuments>();
        services.AddHostedService<OsintWorker>();
    }

    public void MapEndpoints(IEndpointRouteBuilder endpoints)
    {
        var osint = endpoints.MapGroup("/api/osint")
            .WithTags("Osint")
            .RequireAuthorization(Scopes.Policy(Scopes.Osint))
            .WithOsintErrors();
        osint.MapOsintEndpoints();
    }
}

/// <summary>Adds the OSINT entities to the brain database.</summary>
public sealed class OsintModelContributor : IModelContributor
{
    public void Configure(ModelBuilder modelBuilder)
    {
        modelBuilder.Entity<OsintScan>(e =>
        {
            e.ToTable("osint_Scans");
            e.HasOne<Account>().WithMany().HasForeignKey(s => s.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(s => new { s.AccountId, s.CreatedAt });
            e.Property(s => s.Kind).HasConversion<string>();
            e.Property(s => s.Mode).HasConversion<string>();
            e.Property(s => s.State).HasConversion<string>();
        });

        modelBuilder.Entity<OsintFinding>(e =>
        {
            e.ToTable("osint_Findings");
            e.HasOne<Account>().WithMany().HasForeignKey(f => f.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasOne<OsintScan>().WithMany().HasForeignKey(f => f.ScanId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(f => new { f.ScanId, f.Type });
        });

        // No foreign key: the audit outlives the account and the scan it talks about.
        modelBuilder.Entity<OsintAuditEntry>(e =>
        {
            e.ToTable("osint_Audit");
            e.HasIndex(a => a.At);
            e.HasIndex(a => new { a.AccountId, a.Action, a.At });
        });
    }
}

/// <summary>Follows the running scans, imports the ended ones, and purges what the retention says.</summary>
internal sealed class OsintWorker(OsintService service, Microsoft.Extensions.Options.IOptions<OsintOptions> options, TimeProvider time, ILogger<OsintWorker> log) : BackgroundService
{
    private static readonly TimeSpan PurgeEvery = TimeSpan.FromHours(1);

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        var nextPurge = DateTimeOffset.MinValue;
        var interval = TimeSpan.FromMilliseconds(Math.Max(options.Value.PollMilliseconds, 10));
        try
        {
            await service.FailInterruptedAsync(stoppingToken);
            using var timer = new PeriodicTimer(interval);
            do
            {
                try
                {
                    await service.PollAsync(stoppingToken);
                    if (time.GetUtcNow() >= nextPurge)
                    {
                        nextPurge = time.GetUtcNow() + PurgeEvery;
                        await service.PurgeAsync(stoppingToken);
                    }
                }
                catch (Exception e) when (e is not OperationCanceledException)
                {
                    log.LogError(e, "OSINT follow-up failed; it will try again.");
                }
            }
            while (await timer.WaitForNextTickAsync(stoppingToken));
        }
        catch (OperationCanceledException)
        {
            // Shutdown.
        }
    }
}

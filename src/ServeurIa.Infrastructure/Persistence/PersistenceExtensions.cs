using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Design;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Access;
using ServeurIa.Core.Configuration;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Settings;

namespace ServeurIa.Infrastructure.Persistence;

/// <summary>Used until an HTTP-aware <see cref="ICurrentAccount"/> replaces it, and by design-time tooling.</summary>
public sealed class NoCurrentAccount : ICurrentAccount
{
    public Guid? AccountId => null;

    public AccountRole? Role => null;
}

public static class PersistenceExtensions
{
    public const string DatabaseFileName = "serveur-ia.db";

    public static IServiceCollection AddPersistence(this IServiceCollection services)
    {
        services.AddBrainOptions();
        services.TryAddSingleton(TimeProvider.System);
        services.TryAddScoped<ICurrentAccount, NoCurrentAccount>();
        services.AddDbContext<BrainDbContext>((sp, options) =>
            options.UseSqlite($"Data Source={Path.Combine(sp.GetRequiredService<IOptions<BrainOptions>>().Value.DataDir, DatabaseFileName)}"));
        services.TryAddSingleton<ISettingsStore, EfSettingsStore>();
        return services;
    }

    /// <summary>Creates the data folders, applies migrations, and fails work left half-done by a previous run.</summary>
    public static async Task InitializePersistenceAsync(this IServiceProvider services, CancellationToken ct = default)
    {
        var options = services.GetRequiredService<IOptions<BrainOptions>>().Value;
        Directory.CreateDirectory(options.DataDir);
        Directory.CreateDirectory(options.ModelsDir!);

        await using var scope = services.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        await db.Database.MigrateAsync(ct);
        await db.Database.ExecuteSqlRawAsync("PRAGMA journal_mode=WAL;", ct);

        var now = scope.ServiceProvider.GetRequiredService<TimeProvider>().GetUtcNow();
        await db.Tasks.IgnoreQueryFilters()
            .Where(t => t.State == TaskState.Queued || t.State == TaskState.Running)
            .ExecuteUpdateAsync(
                s => s.SetProperty(t => t.State, TaskState.Failed)
                    .SetProperty(t => t.Error, "interrupted by restart")
                    .SetProperty(t => t.EndedAt, now),
                ct);
        await db.Models
            .Where(m => m.State == ModelState.Downloading || m.State == ModelState.Verifying)
            .ExecuteUpdateAsync(
                s => s.SetProperty(m => m.State, ModelState.Failed).SetProperty(m => m.Error, "interrupted by restart"),
                ct);
    }

    public static void Audit(this BrainDbContext db, TimeProvider time, Guid? accountId, string action, string? detail = null) =>
        db.AuditLog.Add(new AuditLogEntry { AccountId = accountId, Action = action, Detail = detail, At = time.GetUtcNow() });
}

/// <summary>Lets <c>dotnet ef migrations add</c> work without starting the host.</summary>
public sealed class BrainDbContextFactory : IDesignTimeDbContextFactory<BrainDbContext>
{
    public BrainDbContext CreateDbContext(string[] args) =>
        new(new DbContextOptionsBuilder<BrainDbContext>().UseSqlite("Data Source=design-time.db").Options, new NoCurrentAccount());
}

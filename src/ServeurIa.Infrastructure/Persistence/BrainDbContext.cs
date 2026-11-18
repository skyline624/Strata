using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.ChangeTracking;
using Microsoft.EntityFrameworkCore.Storage.ValueConversion;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using IModelCacheKeyFactory = Microsoft.EntityFrameworkCore.Infrastructure.IModelCacheKeyFactory;

namespace ServeurIa.Infrastructure.Persistence;

/// <summary>
/// The brain database. Entities implementing <see cref="IAccountOwned"/> are filtered to the current account;
/// background code that must see every account uses <c>IgnoreQueryFilters()</c>.
/// </summary>
public class BrainDbContext : DbContext
{
    private readonly ICurrentAccount _currentAccount;

    private readonly IReadOnlyList<IModelContributor> _contributors;

    public BrainDbContext(DbContextOptions<BrainDbContext> options, ICurrentAccount currentAccount, IEnumerable<IModelContributor>? contributors = null)
        : base(options)
    {
        _currentAccount = currentAccount;
        _contributors = [.. contributors ?? []];
    }

    /// <summary>For derived contexts (tests add their own entities).</summary>
    protected BrainDbContext(DbContextOptions options, ICurrentAccount currentAccount)
        : base(options)
    {
        _currentAccount = currentAccount;
        _contributors = [];
    }

    /// <summary>The model depends on the contributors, and EF caches one model per context type: key it by them.</summary>
    protected override void OnConfiguring(DbContextOptionsBuilder optionsBuilder) =>
        optionsBuilder.ReplaceService<IModelCacheKeyFactory, ContributorsModelCacheKeyFactory>();

    public DbSet<Account> Accounts => Set<Account>();

    public DbSet<ApiKey> ApiKeys => Set<ApiKey>();

    public DbSet<Setting> Settings => Set<Setting>();

    public DbSet<TaskRecord> Tasks => Set<TaskRecord>();

    public DbSet<ModelRecord> Models => Set<ModelRecord>();

    public DbSet<LicenseAcceptance> LicenseAcceptances => Set<LicenseAcceptance>();

    public DbSet<AuditLogEntry> AuditLog => Set<AuditLogEntry>();

    // Read by the global query filters; evaluated per context instance.
    private Guid? CurrentAccountId => _currentAccount.AccountId;

    protected override void ConfigureConventions(ModelConfigurationBuilder configurationBuilder)
    {
        // SQLite cannot order DateTimeOffset text; binary longs keep ordering and comparisons working.
        configurationBuilder.Properties<DateTimeOffset>().HaveConversion<DateTimeOffsetToBinaryConverter>();
        configurationBuilder.Properties<AccountRole>().HaveConversion<string>();
        configurationBuilder.Properties<TaskState>().HaveConversion<string>();
        configurationBuilder.Properties<TaskPriority>().HaveConversion<string>();
        configurationBuilder.Properties<ModelSource>().HaveConversion<string>();
        configurationBuilder.Properties<ModelState>().HaveConversion<string>();
    }

    protected override void OnModelCreating(ModelBuilder modelBuilder)
    {
        modelBuilder.Entity<Account>(e =>
        {
            e.Property(a => a.UserName).UseCollation("NOCASE");
            e.HasIndex(a => a.UserName).IsUnique();
        });

        modelBuilder.Entity<ApiKey>(e =>
        {
            e.HasOne<Account>().WithMany().HasForeignKey(k => k.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(k => k.Prefix);
            e.Property(k => k.Scopes)
                .HasConversion(
                    v => string.Join(',', v),
                    v => v.Length == 0 ? Array.Empty<string>() : v.Split(',', StringSplitOptions.None),
                    new ValueComparer<string[]>(
                        (a, b) => a!.SequenceEqual(b!),
                        v => v.Aggregate(0, (h, s) => HashCode.Combine(h, s)),
                        v => v.ToArray()));
        });

        modelBuilder.Entity<Setting>().HasKey(s => s.Key);
        modelBuilder.Entity<ProjectDraft>(e =>
        {
            e.ToTable("ProjectDrafts");
            e.HasKey(d => new { d.AccountId, d.Key });
            e.HasOne<Account>().WithMany().HasForeignKey(d => d.AccountId).OnDelete(DeleteBehavior.Cascade);
        });

        modelBuilder.Entity<TaskRecord>(e =>
        {
            e.ToTable("Tasks");
            e.HasOne<Account>().WithMany().HasForeignKey(t => t.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(t => new { t.AccountId, t.CreatedAt });
        });

        modelBuilder.Entity<ModelRecord>(e =>
        {
            e.ToTable("Models");
            e.HasIndex(m => new { m.EngineId, m.ModelId, m.FilePath }).IsUnique();
        });

        modelBuilder.Entity<LicenseAcceptance>(e =>
        {
            e.HasOne<Account>().WithMany().HasForeignKey(l => l.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(l => new { l.EngineId, l.ModelId });
        });

        modelBuilder.Entity<AuditLogEntry>(e =>
        {
            e.ToTable("AuditLog");
            e.HasIndex(a => a.At);
        });

        modelBuilder.Entity<MediaAsset>(e =>
        {
            e.ToTable("MediaAssets");
            e.HasOne<Account>().WithMany().HasForeignKey(m => m.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(m => new { m.AccountId, m.Sha256 }).IsUnique();
            e.HasIndex(m => new { m.AccountId, m.CreatedAt });
            e.Property(m => m.Kind).HasConversion<string>();
        });

        modelBuilder.Entity<Lora>(e =>
        {
            e.ToTable("Loras");
            e.HasOne<Account>().WithMany().HasForeignKey(l => l.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.Property(l => l.Name).UseCollation("NOCASE");
            e.HasIndex(l => new { l.AccountId, l.Name }).IsUnique();
        });
        modelBuilder.Entity<MediaGroup>(e =>
        {
            e.ToTable("MediaGroups");
            e.HasOne<Account>().WithMany().HasForeignKey(g => g.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.Property(g => g.Revision).IsConcurrencyToken();
            e.HasMany(g => g.Items).WithOne().HasForeignKey(i => i.GroupId).OnDelete(DeleteBehavior.Cascade);
        });
        modelBuilder.Entity<MediaGroupItem>(e =>
        {
            e.ToTable("MediaGroupItems");
            e.HasKey(i => new { i.GroupId, i.MediaId });
            e.HasOne<MediaAsset>().WithMany().HasForeignKey(i => i.MediaId).OnDelete(DeleteBehavior.Cascade);
        });

        foreach (var contributor in _contributors)
        {
            contributor.Configure(modelBuilder);
        }

        foreach (var type in modelBuilder.Model.GetEntityTypes().Select(t => t.ClrType).Where(t => typeof(IAccountOwned).IsAssignableFrom(t)).ToList())
        {
            typeof(BrainDbContext)
                .GetMethod(nameof(ApplyAccountFilter), System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
                .MakeGenericMethod(type)
                .Invoke(this, [modelBuilder]);
        }
    }

    private void ApplyAccountFilter<T>(ModelBuilder modelBuilder)
        where T : class, IAccountOwned =>
        modelBuilder.Entity<T>().HasQueryFilter(e => e.AccountId == CurrentAccountId);

    private sealed class ContributorsModelCacheKeyFactory : IModelCacheKeyFactory
    {
        public object Create(DbContext context, bool designTime) =>
            (context.GetType(), designTime, context is BrainDbContext brain ? string.Join(',', brain._contributors.Select(c => c.GetType().FullName).Order()) : "");
    }
}

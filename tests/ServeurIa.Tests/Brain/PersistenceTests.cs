using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Access;
using ServeurIa.Core.Settings;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Tests.Brain;

public class PersistenceTests
{
    [Fact]
    public async Task EmptyDatabaseIsCreatedAndMigratedAtStartup()
    {
        using var factory = new BrainFactory();
        using var client = factory.CreateClient();

        Assert.True(File.Exists(Path.Combine(factory.DataDir, PersistenceExtensions.DatabaseFileName)));
        await using var scope = factory.Services.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        Assert.NotEmpty(await db.Database.GetAppliedMigrationsAsync());
        Assert.Empty(await db.Database.GetPendingMigrationsAsync());
        Assert.False(await db.Accounts.AnyAsync());
    }

    [Fact]
    public async Task SettingsRoundTripAsJson()
    {
        using var factory = new BrainFactory();
        using var client = factory.CreateClient();
        var settings = factory.Services.GetRequiredService<ISettingsStore>();

        Assert.Null(await settings.GetAsync<string[]>("modules", default));
        await settings.SetAsync("modules", new[] { "llm", "audio" }, default);
        await settings.SetAsync("modules", new[] { "llm" }, default);

        Assert.Equal(["llm"], (await settings.GetAsync<string[]>("modules", default))!);
    }

    [Fact]
    public async Task AnAccountNeverSeesAnotherAccountsData()
    {
        var dbPath = Path.Combine(Directory.CreateTempSubdirectory("sia-notes-").FullName, "notes.db");
        var options = new DbContextOptionsBuilder<NoteDbContext>().UseSqlite($"Data Source={dbPath}").Options;
        var alice = new FixedAccount(Guid.NewGuid());
        var bob = new FixedAccount(Guid.NewGuid());

        await using (var setup = new NoteDbContext(options, new FixedAccount(null)))
        {
            await setup.Database.EnsureCreatedAsync();
        }

        await using (var asAlice = new NoteDbContext(options, alice))
        {
            asAlice.Notes.Add(new Note { AccountId = alice.AccountId!.Value, Text = "alice secret" });
            await asAlice.SaveChangesAsync();
        }

        await using var asBob = new NoteDbContext(options, bob);
        asBob.Notes.Add(new Note { AccountId = bob.AccountId!.Value, Text = "bob secret" });
        await asBob.SaveChangesAsync();

        Assert.Equal(["bob secret"], await asBob.Notes.Select(n => n.Text).ToListAsync());
        await using (var againAsAlice = new NoteDbContext(options, alice))
        {
            Assert.Equal(["alice secret"], await againAsAlice.Notes.Select(n => n.Text).ToListAsync());
        }

        await using (var anonymous = new NoteDbContext(options, new FixedAccount(null)))
        {
            Assert.Empty(await anonymous.Notes.ToListAsync());
            Assert.Equal(2, await anonymous.Notes.IgnoreQueryFilters().CountAsync());
        }

        Microsoft.Data.Sqlite.SqliteConnection.ClearAllPools();
    }

    private sealed class FixedAccount(Guid? id) : ICurrentAccount
    {
        public Guid? AccountId { get; } = id;

        public AccountRole? Role => null;
    }

    private sealed class Note : IAccountOwned
    {
        public Guid Id { get; set; } = Guid.NewGuid();

        public Guid AccountId { get; set; }

        public string Text { get; set; } = "";
    }

    private sealed class NoteDbContext(DbContextOptions<NoteDbContext> options, ICurrentAccount account) : BrainDbContext(options, account)
    {
        public DbSet<Note> Notes => Set<Note>();
    }
}

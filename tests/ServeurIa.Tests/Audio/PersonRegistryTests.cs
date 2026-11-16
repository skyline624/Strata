using Microsoft.Data.Sqlite;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Options;
using ServeurIa.Core.Access;
using ServeurIa.Core.Domain;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio;
using ServeurIa.Modules.Audio.Domain;
using ServeurIa.Modules.Audio.Pipeline;

namespace ServeurIa.Tests.Audio;

/// <summary>The registry on a real SQLite database with the real model and account filter.</summary>
public sealed class PersonRegistryTests : IDisposable
{
    private readonly SqliteConnection _connection = new("Data Source=:memory:");
    private readonly Guid _alice = Guid.NewGuid();
    private readonly Guid _bob = Guid.NewGuid();

    public PersonRegistryTests()
    {
        _connection.Open();
        using var setup = Context(null);
        setup.Database.EnsureCreated();
        foreach (var (id, name) in new[] { (_alice, "alice"), (_bob, "bob") })
        {
            setup.Accounts.Add(new Account { Id = id, UserName = name, CreatedAt = DateTimeOffset.UtcNow });
        }

        setup.SaveChanges();
    }

    public void Dispose() => _connection.Dispose();

    private sealed class Current(Guid? id) : ICurrentAccount
    {
        public Guid? AccountId => id;

        public AccountRole? Role => null;
    }

    private BrainDbContext Context(Guid? account) =>
        new(new DbContextOptionsBuilder<BrainDbContext>().UseSqlite(_connection).Options, new Current(account), [new AudioModel()]);

    private static PersonRegistry Registry(BrainDbContext db) => new(db, Options.Create(new AudioOptions()), TimeProvider.System);

    private static float[] Vector(float seed = 1) => [seed, 2, 3, 4];

    private static async Task<AudioException> Refused(Func<Task> action) => await Assert.ThrowsAsync<AudioException>(action);

    [Fact]
    public async Task AVoicePrintNeedsConsentEnoughSpeechAndAUsableVector()
    {
        await using var db = Context(_alice);
        var registry = Registry(db);
        var person = await registry.CreateAsync(_alice, "Alice A", null, default);

        Assert.Equal(400, (await Refused(() => registry.AddPrintAsync(person, Vector(), "m", 10, "s", consent: false, default))).Status);
        Assert.Equal(400, (await Refused(() => registry.AddPrintAsync(person, Vector(), "m", 2.9, "s", true, default))).Status);
        Assert.Equal(400, (await Refused(() => registry.AddPrintAsync(person, [float.NaN, 1], "m", 10, "s", true, default))).Status);
        Assert.Equal(400, (await Refused(() => registry.AddPrintAsync(person, [0, 0, 0], "m", 10, "s", true, default))).Status);
        Assert.Equal(400, (await Refused(() => registry.AddPrintAsync(person, Vector(), "", 10, "s", true, default))).Status);
        Assert.Empty(await db.Set<VoicePrint>().ToListAsync());

        var print = await registry.AddPrintAsync(person, Vector(), "m", 3, "transcription:x:SPEAKER_00", true, default);
        Assert.NotEqual(default, print.ConsentAt);
        Assert.Equal(Vector(), (await db.Set<VoicePrint>().SingleAsync()).Vector);
    }

    [Fact]
    public async Task APersonKeepsItsFiveLongestPrints()
    {
        await using var db = Context(_alice);
        var registry = Registry(db);
        var person = await registry.CreateAsync(_alice, "Alice A", null, default);
        foreach (var seconds in new[] { 4.0, 5, 6, 7, 8 })
        {
            await registry.AddPrintAsync(person, Vector((float)seconds), "m", seconds, "s", true, default);
        }

        await registry.AddPrintAsync(person, Vector(9), "m", 9, "s", true, default); // pushes out the 4 s print
        var tooShort = await Refused(() => registry.AddPrintAsync(person, Vector(3), "m", 3.5, "s", true, default));

        Assert.Equal(409, tooShort.Status);
        var kept = await db.Set<VoicePrint>().Select(p => p.SpeechSeconds).OrderBy(x => x).ToListAsync();
        Assert.Equal([5.0, 6, 7, 8, 9], kept);
    }

    [Fact]
    public async Task AccountsNeverSeeEachOthersPeopleOrPrints()
    {
        Guid aliceId;
        await using (var db = Context(_alice))
        {
            var registry = Registry(db);
            var person = await registry.CreateAsync(_alice, "Shared Name", ["Al"], default);
            aliceId = person.Id;
            await registry.AddPrintAsync(person, Vector(), "m", 10, "s", true, default);
        }

        await using var bobDb = Context(_bob);
        var bob = Registry(bobDb);
        Assert.Empty(await bob.ListAsync(default));
        Assert.Equal(404, (await Refused(() => bob.GetAsync(aliceId, default))).Status);
        Assert.Empty(await bobDb.Set<VoicePrint>().ToListAsync());
        // the same name is free in another account, and also not matched by FindOrCreate
        var bobsPerson = await bob.FindOrCreateAsync(_bob, "shared name", default);
        Assert.NotEqual(aliceId, bobsPerson.Id);
        Assert.Single(await bob.ListAsync(default));

        await using var aliceDb = Context(_alice);
        var aliceList = await Registry(aliceDb).ListAsync(default);
        Assert.Equal(aliceId, Assert.Single(aliceList).Id);
        Assert.Single(aliceList[0].Prints);

        await using var anonymous = Context(null);
        Assert.Empty(await anonymous.Set<Person>().ToListAsync());
        Assert.Empty(await anonymous.Set<VoicePrint>().ToListAsync());
    }

    [Fact]
    public async Task NamesAreUniquePerAccountIgnoringCaseAndAliasesCount()
    {
        await using var db = Context(_alice);
        var registry = Registry(db);
        var person = await registry.CreateAsync(_alice, "Alice A", ["Ali"], default);

        Assert.Equal(409, (await Refused(() => registry.CreateAsync(_alice, "alice a", null, default))).Status);
        Assert.Equal(409, (await Refused(() => registry.CreateAsync(_alice, "ALI", null, default))).Status);
        Assert.Equal(person.Id, (await registry.FindOrCreateAsync(_alice, "ali", default)).Id);
        var renamed = await registry.UpdateAsync(person, "  Alice   B ", ["Alice B", "x", "X"], default);
        Assert.Equal("Alice B", renamed.Name);
        Assert.Equal(["x"], renamed.Aliases);
    }

    [Theory]
    [InlineData("SPEAKER_03")]
    [InlineData("")]
    [InlineData("   ")]
    [InlineData("bad\u0007name")]
    public void BadNamesAreRefused(string name) => Assert.Equal(400, Assert.Throws<AudioException>(() => PersonRegistry.CleanName(name)).Status);

    [Fact]
    public async Task MergingMovesPrintsKeepsTheNameAsAliasAndRebindsTranscriptions()
    {
        await using var db = Context(_alice);
        var registry = Registry(db);
        var from = await registry.CreateAsync(_alice, "Bobby", null, default);
        var into = await registry.CreateAsync(_alice, "Robert", null, default);
        foreach (var seconds in new[] { 4.0, 5, 6 })
        {
            await registry.AddPrintAsync(from, Vector((float)seconds), "m", seconds, "s", true, default);
        }

        foreach (var seconds in new[] { 7.0, 8, 9 })
        {
            await registry.AddPrintAsync(into, Vector((float)seconds), "m", seconds, "s", true, default);
        }

        var transcription = new Transcription { AccountId = _alice, Title = "t", Status = TranscriptionStatus.Succeeded, CreatedAt = DateTimeOffset.UtcNow };
        Stored.Set(transcription, [], [new StoredSpeaker("SPEAKER_00", from.Id, 0.9, 10, null, null)]);
        db.Add(transcription);
        await db.SaveChangesAsync();

        await registry.MergeAsync(from, into, default);

        var people = await registry.ListAsync(default);
        var merged = Assert.Single(people);
        Assert.Equal("Robert", merged.Name);
        Assert.Contains("Bobby", merged.Aliases);
        Assert.Equal([9.0, 8, 7, 6, 5], merged.Prints.Select(p => p.SpeechSeconds));
        Assert.Equal(into.Id, Stored.Speakers(await db.Set<Transcription>().SingleAsync()).Single().PersonId);
        Assert.Equal(400, (await Refused(() => registry.MergeAsync(into, into, default))).Status);
    }

    [Fact]
    public async Task PurgeKeepsThePersonAndDeleteRemovesEverythingIncludingBindings()
    {
        await using var db = Context(_alice);
        var registry = Registry(db);
        var person = await registry.CreateAsync(_alice, "Alice A", null, default);
        await registry.AddPrintAsync(person, Vector(), "m", 10, "s", true, default);
        var transcription = new Transcription { AccountId = _alice, Title = "t", Status = TranscriptionStatus.Succeeded, CreatedAt = DateTimeOffset.UtcNow };
        Stored.Set(transcription, [], [new StoredSpeaker("SPEAKER_00", person.Id, 0.9, 10, "m", Vector())]);
        db.Add(transcription);
        await db.SaveChangesAsync();

        await registry.PurgePrintsAsync(person, default);
        Assert.Empty(await db.Set<VoicePrint>().ToListAsync());
        Assert.Single(await db.Set<Person>().ToListAsync());

        await registry.AddPrintAsync(person, Vector(), "m", 10, "s", true, default);
        await registry.DeleteAsync(person, default);

        Assert.Empty(await db.Set<Person>().ToListAsync());
        Assert.Empty(await db.Set<VoicePrint>().ToListAsync());
        Assert.Null(Stored.Speakers(await db.Set<Transcription>().SingleAsync()).Single().PersonId);
    }
}

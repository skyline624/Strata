using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Hosting;
using ServeurIa.Infrastructure.Hosting;
using ServeurIa.Modules.Audio;
using ServeurIa.Modules.Audio.Pipeline;
using ServeurIa.Tests.Brain;
using ServeurIa.Tests.Engines;

namespace ServeurIa.Tests.Audio;

/// <summary>
/// Voice print import by recomputation: the brain on the FakeEngine, whose EmbedVoice always answers the same
/// 4-value vector of model "fake-audio". Clips are silent WAV files whose length is what the import looks at.
/// </summary>
public sealed class VoiceImportTests : IDisposable
{
    private const string Statement = "I attest that these people agreed to keep their voice print.";

    private readonly BrainFactory _factory;
    private readonly List<HttpClient> _clients = [];

    public VoiceImportTests()
    {
        _factory = new BrainFactory(configure: s => s.AddSingleton<IHostProbe>(new FakeHostProbe(2)));
        var dir = Path.Combine(_factory.EnginesDir, "fake-audio");
        Directory.CreateDirectory(dir);
        var yaml = File.ReadAllText(Path.Combine(FakeEngineProcess.BinDir, "engine.yaml"))
            .Replace("id: fake-engine", "id: fake-audio", StringComparison.Ordinal)
            .Replace("module: llm", "module: audio", StringComparison.Ordinal)
            .Replace("{engineDir}", FakeEngineProcess.BinDir.Replace('\\', '/'), StringComparison.Ordinal);
        File.WriteAllText(Path.Combine(dir, "engine.yaml"), yaml);
    }

    public void Dispose()
    {
        _clients.ForEach(c => c.Dispose());
        _factory.Dispose();
    }

    private static byte[] Silence(double seconds)
    {
        var pcm = new byte[(int)(seconds * 16000) * 2];
        return [.. Wav.Header(pcm.Length, 16000), .. pcm];
    }

    private sealed record Spec(string Name, string[]? Aliases, bool? CreateNew, (string Source, double Seconds)[] Clips);

    private static MultipartFormDataContent Form(Guid? account, IEnumerable<Spec> specs, bool consent = true)
    {
        var form = new MultipartFormDataContent();
        var n = 0;
        var persons = new List<object>();
        foreach (var spec in specs)
        {
            var clips = new List<object>();
            foreach (var (source, seconds) in spec.Clips)
            {
                var part = $"clip{n++}";
                form.Add(new ByteArrayContent(Silence(seconds)), part, part + ".wav");
                clips.Add(new { file = part, source });
            }

            persons.Add(new { name = spec.Name, aliases = spec.Aliases, createNew = spec.CreateNew, clips });
        }

        var manifest = new
        {
            account,
            consent = consent ? new { attestedBy = "the owner", attestedAt = DateTimeOffset.UtcNow.AddHours(-1), statement = Statement } : null,
            persons,
        };
        form.Add(new StringContent(JsonSerializer.Serialize(manifest)), "manifest");
        return form;
    }

    private static async Task<JsonElement> Post(HttpClient client, MultipartFormDataContent form, bool apply, HttpStatusCode expected = HttpStatusCode.OK)
    {
        var response = await client.PostAsync($"/api/audio/persons/import?apply={apply.ToString().ToLowerInvariant()}", form);
        Assert.Equal(expected, response.StatusCode);
        return await BrainFactory.Json(response);
    }

    private async Task<(HttpClient Admin, HttpClient Bob, Guid BobId)> SetupAsync()
    {
        var admin = await _factory.AdminAsync();
        var bobId = await _factory.CreateAccountAsync(admin, "bob");
        var bob = await _factory.LoginAsync("bob");
        _clients.AddRange([admin, bob]);
        return (admin, bob, bobId);
    }

    private static async Task<JsonElement[]> Persons(HttpClient client) =>
        await client.GetFromJsonAsync<JsonElement[]>("/api/audio/persons") ?? [];

    private static Spec Person(string name, params (string, double)[] clips) => new(name, null, null, clips);

    [Fact]
    public async Task ADryRunReportsThePlanAndWritesNothing()
    {
        var (admin, bob, bobId) = await SetupAsync();

        // dry-run is the default
        var response = await admin.PostAsync("/api/audio/persons/import", Form(bobId, [Person("Ann", ("talktrack:r1:SPEAKER_00", 4), ("talktrack:r2:SPEAKER_01", 6)), Person("Ben", ("talktrack:r1:SPEAKER_01", 2))]));
        var report = await BrainFactory.Json(response);

        Assert.False(report.GetProperty("applied").GetBoolean());
        Assert.Equal(1, report.GetProperty("personsCreated").GetInt32());
        Assert.Equal(2, report.GetProperty("printsAdded").GetInt32());
        Assert.Equal(1, report.GetProperty("printsRejected").GetInt32());
        var ben = report.GetProperty("persons")[1];
        Assert.Equal("skip", ben.GetProperty("action").GetString());
        Assert.Equal("tooShort", ben.GetProperty("clips")[0].GetProperty("status").GetString());
        Assert.Empty(await Persons(bob));
        Assert.Empty(await Persons(admin));
    }

    [Fact]
    public async Task ApplyStoresPrintsForTheTargetAccountWithConsentAndSourceAndIsIdempotent()
    {
        var (admin, bob, bobId) = await SetupAsync();
        var specs = new[] { new Spec("Ann", ["Annie"], null, [("talktrack:r1:SPEAKER_00", 4), ("talktrack:r2:SPEAKER_01", 6)]) };

        var report = await Post(admin, Form(bobId, specs), apply: true);

        Assert.True(report.GetProperty("applied").GetBoolean());
        Assert.Equal(2, report.GetProperty("printsAdded").GetInt32());
        Assert.Equal(1, report.GetProperty("persons")[0].GetProperty("aliasesAdded").GetInt32());
        var ann = Assert.Single(await Persons(bob));
        Assert.Equal(new[] { "Annie" }, ann.GetProperty("aliases").EnumerateArray().Select(a => a.GetString()).ToArray());
        var prints = ann.GetProperty("prints").EnumerateArray().ToList();
        Assert.Equal(2, prints.Count);
        Assert.Equal(new[] { "talktrack:r2:SPEAKER_01", "talktrack:r1:SPEAKER_00" }, prints.Select(p => p.GetProperty("source").GetString()));
        Assert.All(prints, p =>
        {
            Assert.Equal("fake-audio", p.GetProperty("modelId").GetString());
            Assert.True(p.GetProperty("consentAt").GetDateTimeOffset() < DateTimeOffset.UtcNow.AddMinutes(-30));
        });
        Assert.Equal(new[] { 6.0, 4.0 }, prints.Select(p => p.GetProperty("speechSeconds").GetDouble()));
        Assert.Empty(await Persons(admin)); // the caller's own account is untouched

        var again = await Post(admin, Form(bobId, specs), apply: true);

        Assert.Equal(0, again.GetProperty("printsAdded").GetInt32());
        Assert.Equal(2, again.GetProperty("printsExisting").GetInt32());
        Assert.Equal(1, again.GetProperty("personsMerged").GetInt32());
        Assert.Equal(2, Assert.Single(await Persons(bob)).GetProperty("prints").GetArrayLength());
    }

    [Fact]
    public async Task ANameMatchesAnExistingPersonWithoutCaseAndCreateNewRefusesTheMerge()
    {
        var (admin, bob, bobId) = await SetupAsync();
        await bob.PostAsJsonAsync("/api/audio/persons", new { name = "Carol", aliases = new[] { "Caro" } });

        var refused = await Post(admin, Form(bobId, [new Spec("CAROL", null, true, [("talktrack:r1:SPEAKER_00", 5)])]), apply: true);
        Assert.Equal("conflict", refused.GetProperty("persons")[0].GetProperty("action").GetString());
        Assert.Empty(Assert.Single(await Persons(bob)).GetProperty("prints").EnumerateArray());

        // an existing alias matches too; the alias taken by another person is skipped
        await bob.PostAsJsonAsync("/api/audio/persons", new { name = "Dan" });
        var merged = await Post(admin, Form(bobId, [new Spec("caro", ["Dan", "Cass"], null, [("talktrack:r1:SPEAKER_00", 5)])]), apply: true);
        var person = merged.GetProperty("persons")[0];
        Assert.Equal("merge", person.GetProperty("action").GetString());
        Assert.Equal(1, person.GetProperty("aliasesAdded").GetInt32());
        Assert.Equal(1, person.GetProperty("aliasesSkipped").GetInt32());
        var carol = (await Persons(bob)).Single(p => p.GetProperty("name").GetString() == "Carol");
        Assert.Single(carol.GetProperty("prints").EnumerateArray());
    }

    [Fact]
    public async Task OnlyTheLongestPrintsAreKept()
    {
        var (admin, bob, bobId) = await SetupAsync();
        var clips = Enumerable.Range(0, 7).Select(i => ($"talktrack:r{i}:SPEAKER_00", 4.0 + i)).ToArray();

        var report = await Post(admin, Form(bobId, [Person("Eve", clips)]), apply: true);

        Assert.Equal(5, report.GetProperty("printsAdded").GetInt32());
        Assert.Equal(2, report.GetProperty("printsRejected").GetInt32());
        var statuses = report.GetProperty("persons")[0].GetProperty("clips").EnumerateArray().Select(c => c.GetProperty("status").GetString()).ToArray();
        Assert.Equal(new[] { "overflow", "overflow", "new", "new", "new", "new", "new" }, statuses);
        var kept = Assert.Single(await Persons(bob)).GetProperty("prints").EnumerateArray().Select(p => p.GetProperty("speechSeconds").GetDouble()).ToArray();
        Assert.Equal(new[] { 10.0, 9.0, 8.0, 7.0, 6.0 }, kept);

        // a later import of a longer clip evicts the shortest print
        var longer = await Post(admin, Form(bobId, [Person("Eve", ("talktrack:rX:SPEAKER_00", 20))]), apply: true);
        Assert.Equal(1, longer.GetProperty("printsEvicted").GetInt32());
        Assert.Equal(new[] { 20.0, 10.0, 9.0, 8.0, 7.0 }, Assert.Single(await Persons(bob)).GetProperty("prints").EnumerateArray().Select(p => p.GetProperty("speechSeconds").GetDouble()).ToArray());
    }

    [Fact]
    public async Task TheManifestNeedsAnExplicitAccountAnAttestationAndAReadableClip()
    {
        var (admin, bob, bobId) = await SetupAsync();
        var specs = new[] { Person("Fay", ("talktrack:r1:SPEAKER_00", 5)) };

        await Post(admin, Form(null, specs), apply: false, HttpStatusCode.BadRequest);
        await Post(admin, Form(Guid.NewGuid(), specs), apply: false, HttpStatusCode.NotFound);
        await Post(admin, Form(bobId, specs, consent: false), apply: true, HttpStatusCode.BadRequest);
        Assert.Empty(await Persons(bob));

        using var broken = new MultipartFormDataContent();
        broken.Add(new ByteArrayContent(new byte[100]), "clip0", "clip0.wav");
        broken.Add(new StringContent(JsonSerializer.Serialize(new
        {
            account = bobId,
            consent = new { attestedBy = "the owner", attestedAt = DateTimeOffset.UtcNow, statement = Statement },
            persons = new[] { new { name = "Gus", clips = new object[] { new { file = "clip0", source = "talktrack:r1:SPEAKER_00" }, new { file = "nope", source = "talktrack:r1:SPEAKER_01" } } } },
        })), "manifest");
        var report = await Post(admin, broken, apply: true);
        Assert.Equal(2, report.GetProperty("printsRejected").GetInt32());
        Assert.All(report.GetProperty("persons")[0].GetProperty("clips").EnumerateArray(), c => Assert.Equal("invalid", c.GetProperty("status").GetString()));
    }

    [Fact]
    public async Task OnlyAnAdminMayImport()
    {
        var (admin, bob, bobId) = await SetupAsync();
        var specs = new[] { Person("Hal", ("talktrack:r1:SPEAKER_00", 5)) };

        Assert.Equal(HttpStatusCode.Forbidden, (await bob.PostAsync("/api/audio/persons/import?apply=true", Form(bobId, specs))).StatusCode);
        Assert.Empty(await Persons(bob));
        Assert.Equal(HttpStatusCode.Forbidden, (await bob.GetAsync($"/api/audio/persons/import/validation?account={bobId}")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await bob.DeleteAsync($"/api/audio/persons/import?account={bobId}&sourcePrefix=talktrack:")).StatusCode);
    }

    [Fact]
    public async Task RollbackDeletesThePrintsBySourcePrefixAndOptionallyTheEmptiedPersons()
    {
        var (admin, bob, bobId) = await SetupAsync();
        await bob.PostAsJsonAsync("/api/audio/persons", new { name = "Ida" });
        await Post(admin, Form(bobId, [Person("Ida", ("talktrack:r1:SPEAKER_00", 5)), Person("Jon", ("talktrack:r1:SPEAKER_01", 6)), Person("Kim", ("other:r1:SPEAKER_00", 7))]), apply: true);

        Assert.Equal(HttpStatusCode.BadRequest, (await admin.DeleteAsync($"/api/audio/persons/import?sourcePrefix=talktrack:")).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.DeleteAsync($"/api/audio/persons/import?account={bobId}&sourcePrefix=t")).StatusCode);
        var deleted = await BrainFactory.Json(await admin.DeleteAsync($"/api/audio/persons/import?account={bobId}&sourcePrefix=talktrack:&deleteEmptyPersons=true"));

        Assert.Equal(2, deleted.GetProperty("printsDeleted").GetInt32());
        Assert.Equal(2, deleted.GetProperty("personsDeleted").GetInt32());
        var left = await Persons(bob);
        Assert.Equal(new[] { "Kim" }, left.Select(p => p.GetProperty("name").GetString()).ToArray());
        Assert.Single(left[0].GetProperty("prints").EnumerateArray());
    }

    [Fact]
    public async Task ValidationReportsTheLeaveOneOutCountsOfTheAccount()
    {
        var (admin, bob, bobId) = await SetupAsync();
        await Post(admin, Form(bobId, [Person("Lea", ("talktrack:r1:SPEAKER_00", 5), ("talktrack:r2:SPEAKER_00", 6)), Person("Max", ("talktrack:r1:SPEAKER_01", 5), ("talktrack:r2:SPEAKER_01", 6)), Person("Zed", ("talktrack:r3:SPEAKER_00", 5))]), apply: true);

        var report = await BrainFactory.Json(await admin.GetAsync($"/api/audio/persons/import/validation?account={bobId}"));

        Assert.Equal(0.55, report.GetProperty("threshold").GetDouble());
        Assert.Equal(0.08, report.GetProperty("margin").GetDouble());
        var row = Assert.Single(report.GetProperty("models").EnumerateArray());
        Assert.Equal("fake-audio", row.GetProperty("modelId").GetString());
        Assert.Equal(4, row.GetProperty("vectorLength").GetInt32());
        Assert.Equal(2, row.GetProperty("persons").GetInt32());
        Assert.Equal(4, row.GetProperty("tested").GetInt32());
    }

    [Fact]
    public void LeaveOneOutCountsCorrectWrongAndUnrecognisedPrints()
    {
        Guid a = Guid.NewGuid(), b = Guid.NewGuid(), c = Guid.NewGuid();
        LooPrint P(Guid person, params float[] v) => new(person, "m", v);
        var prints = new[]
        {
            P(a, 1, 0, 0), P(a, 0.9f, 0.1f, 0), // a: found each other
            P(b, 0, 1, 0), P(b, 0, 0.9f, 0.1f), // b: found each other
            P(c, 1, 0.05f, 0), // c has a single print: never tested, but a competitor of a
            P(a, 0, 0, 1), // a's odd print: nearest to nobody above the threshold
        };

        var row = Assert.Single(VoiceImportService.LeaveOneOut(prints, new AudioOptions()));

        Assert.Equal(2, row.Persons);
        Assert.Equal(5, row.Tested);
        Assert.Equal(2, row.Correct); // the two prints of b
        Assert.Equal(0, row.WrongPerson);
        Assert.Equal(3, row.Unrecognised); // two of a hide behind c (margin), the odd one is too far from everyone
        Assert.Equal(0.4, row.Accuracy);
        Assert.Equal(3, row.VectorLength);
    }

    [Fact]
    public void LeaveOneOutOnlyComparesPrintsOfTheSameModel()
    {
        Guid a = Guid.NewGuid(), b = Guid.NewGuid();
        var rows = VoiceImportService.LeaveOneOut(
            [new(a, "m1", [1, 0]), new(a, "m1", [1, 0.1f]), new(b, "m2", [1, 0]), new(b, "m2", [1, 0.2f])],
            new AudioOptions());

        Assert.Equal(new[] { "m1", "m2" }, rows.Select(r => r.ModelId));
        Assert.All(rows, r => Assert.Equal(2, r.Tested));
        Assert.All(rows, r => Assert.Equal(2, r.Correct));
    }
}

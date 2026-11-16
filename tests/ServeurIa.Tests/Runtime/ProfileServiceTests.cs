using System.Text.Json;
using ServeurIa.Core.Engines;
using ServeurIa.Core.Profiles;
using ServeurIa.Infrastructure.Profiles;
using ServeurIa.Infrastructure.Settings;

namespace ServeurIa.Tests.Runtime;

public sealed class ProfileServiceTests : IDisposable
{
    private readonly InMemorySettingsStore _store = new();
    private readonly ProfileService _service;

    public ProfileServiceTests() => _service = new ProfileService(_store);

    public void Dispose() => _service.Dispose();

    private static Profile Game() => new(
        "game",
        "game",
        new Dictionary<string, IReadOnlyList<string>> { ["any"] = ["*"], ["0"] = ["whisper", "llama"], ["1"] = [] });

    [Fact]
    public async Task FirstStartCreatesTheNormalProfileAndActivatesIt()
    {
        var profiles = await _service.ListAsync(CancellationToken.None);

        var normal = Assert.Single(profiles);
        Assert.Equal("normal", normal.Name);
        Assert.True(normal.Allows("any-engine", 0));
        Assert.True(normal.Allows("any-engine", 7));
        Assert.Equal("normal", (await _service.GetActiveAsync(CancellationToken.None)).Name);
        Assert.NotNull(await _store.GetAsync<List<Profile>>(ProfileService.ProfilesKey, CancellationToken.None));
    }

    [Fact]
    public async Task ProfilesPersistInTheSettingsStore()
    {
        await _service.SaveAsync(Game(), CancellationToken.None);
        await _service.SetActiveAsync("game", CancellationToken.None);

        using var reloaded = new ProfileService(_store);

        Assert.Equal(["normal", "game"], (await reloaded.ListAsync(CancellationToken.None)).Select(p => p.Name));
        Assert.Equal("game", (await reloaded.GetActiveAsync(CancellationToken.None)).Name);
    }

    [Fact]
    public void AnExplicitCardRuleBeatsTheAnyRuleAndAMissingRuleForbids()
    {
        var game = Game();

        Assert.True(game.Allows("whisper", 0));
        Assert.False(game.Allows("maya", 0)); // card 0 is explicit and does not list maya
        Assert.False(game.Allows("whisper", 1)); // card 1 is explicit and empty
        Assert.True(game.Allows("maya", 2)); // card 2 falls back to "any"
        Assert.False(new Profile("x", "normal", new Dictionary<string, IReadOnlyList<string>> { ["0"] = ["*"] }).Allows("maya", 1));
    }

    [Fact]
    public async Task RefusesInvalidProfilesAndTheDeletionOfTheActiveOne()
    {
        await Assert.ThrowsAsync<ArgumentException>(() => _service.SaveAsync(new Profile("Bad Name", "normal", Game().AllowedEngines), CancellationToken.None));
        await Assert.ThrowsAsync<ArgumentException>(() => _service.SaveAsync(
            new Profile("ok", "normal", new Dictionary<string, IReadOnlyList<string>> { ["gpu0"] = ["*"] }),
            CancellationToken.None));
        await Assert.ThrowsAsync<KeyNotFoundException>(() => _service.SetActiveAsync("ghost", CancellationToken.None));
        await Assert.ThrowsAsync<InvalidOperationException>(() => _service.DeleteAsync("normal", CancellationToken.None));
        Assert.False(await _service.DeleteAsync("ghost", CancellationToken.None));
    }

    [Fact]
    public async Task ChangingTheActiveProfileRaisesTheEvent()
    {
        var raised = 0;
        _service.ActiveChanged += () => raised++;
        await _service.SaveAsync(Game(), CancellationToken.None);
        Assert.Equal(0, raised); // saving another profile changes nothing for the scheduler

        await _service.SetActiveAsync("game", CancellationToken.None);
        await _service.SaveAsync(Game() with { EngineArgsProfile = "other" }, CancellationToken.None); // editing the active one does

        Assert.Equal(2, raised);
    }

    [Fact]
    public async Task EnabledModulesAreNullUntilConfiguredThenSortedAndDeduplicated()
    {
        Assert.Null(await _service.GetEnabledModulesAsync(CancellationToken.None));

        await _service.SetEnabledModulesAsync(["llm", "audio", "llm"], CancellationToken.None);

        Assert.Equal(["audio", "llm"], await _service.GetEnabledModulesAsync(CancellationToken.None));
        await Assert.ThrowsAsync<ArgumentException>(() => _service.SetEnabledModulesAsync([" "], CancellationToken.None));
    }

    [Fact]
    public async Task ExportThenImportGivesTheSameConfigurationAndTheSameYaml()
    {
        await _service.SaveAsync(Game(), CancellationToken.None);
        await _service.SetEnabledModulesAsync(["llm", "audio"], CancellationToken.None);
        await _service.SetActiveAsync("game", CancellationToken.None);
        var yaml = await _service.ExportYamlAsync(CancellationToken.None);

        using var other = new ProfileService(new InMemorySettingsStore());
        await other.ImportYamlAsync(yaml, CancellationToken.None);
        var again = await other.ExportYamlAsync(CancellationToken.None);

        Assert.Equal(yaml, again);
        Assert.Equal("game", (await other.GetActiveAsync(CancellationToken.None)).Name);
        Assert.Equal(["audio", "llm"], await other.GetEnabledModulesAsync(CancellationToken.None));
        Assert.Equal(
            JsonSerializer.Serialize(await _service.ListAsync(CancellationToken.None)),
            JsonSerializer.Serialize(await other.ListAsync(CancellationToken.None)));
        Assert.Contains("activeProfile: game", yaml, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ImportReplacesTheCurrentConfiguration()
    {
        await _service.SaveAsync(Game(), CancellationToken.None);

        await _service.ImportYamlAsync(
            """
            activeProfile: night
            profiles:
              - name: night
                engineArgsProfile: normal
                allowedEngines:
                  any: ["*"]
            """,
            CancellationToken.None);

        Assert.Equal(["night"], (await _service.ListAsync(CancellationToken.None)).Select(p => p.Name));
        Assert.Equal("night", (await _service.GetActiveAsync(CancellationToken.None)).Name);
        Assert.Null(await _service.GetEnabledModulesAsync(CancellationToken.None));
    }

    [Theory]
    [InlineData("not: [valid")]
    [InlineData("profiles: []")]
    [InlineData("activeProfile: ghost\nprofiles:\n  - name: a\n    engineArgsProfile: normal\n    allowedEngines: { any: ['*'] }")]
    [InlineData("profiles:\n  - name: BAD\n    engineArgsProfile: normal")]
    public async Task AnInvalidImportChangesNothing(string yaml)
    {
        await _service.SaveAsync(Game(), CancellationToken.None);
        var before = await _service.ExportYamlAsync(CancellationToken.None);

        await Assert.ThrowsAsync<ArgumentException>(() => _service.ImportYamlAsync(yaml, CancellationToken.None));

        Assert.Equal(before, await _service.ExportYamlAsync(CancellationToken.None));
    }

    [Fact]
    public async Task SwitchingNormalToGameToNormalWaitsForRunningLeasesThenStopsTheEnginesNoLongerAllowed()
    {
        var engine = TestKit.FakeManifest(gpuMin: 1, gpuMax: 1, vramMibPerGpu: 20000);
        await using var h = new RuntimeHarness(2, engine);
        // The game profile keeps card 0 for the game: nothing may run there.
        await h.Profiles.SaveAsync(new Profile("game", "normal", new Dictionary<string, IReadOnlyList<string>> { ["any"] = ["*"], ["0"] = [] }), CancellationToken.None);
        var lease = await h.AcquireAsync();
        Assert.Equal([0], lease.Gpus);

        var activation = h.Activator.ActivateAsync("game", CancellationToken.None);
        await Task.Delay(700);
        Assert.False(activation.IsCompleted, "the engine on card 0 is still working");
        Assert.Equal(InstanceState.Ready, lease.Instance.State);
        Assert.Equal("game", (await h.Profiles.GetActiveAsync(CancellationToken.None)).Name); // new placements already follow it

        await lease.DisposeAsync();
        await activation.WaitAsync(TimeSpan.FromSeconds(30));

        Assert.Equal(InstanceState.Stopped, lease.Instance.State);
        Assert.Empty(h.Supervisor.Instances);
        TestKit.AssertProcessGone(lease.Instance.ProcessId);

        var underGame = await h.AcquireAsync();
        Assert.Equal([1], underGame.Gpus);

        await h.Activator.ActivateAsync("normal", CancellationToken.None).WaitAsync(TimeSpan.FromSeconds(30));
        Assert.Equal(InstanceState.Ready, underGame.Instance.State); // card 1 stays allowed: nothing is stopped
        Assert.Equal("normal", (await h.Profiles.GetActiveAsync(CancellationToken.None)).Name);
    }

    [Fact]
    public async Task AnIdleEngineOnAForbiddenCardIsStoppedAtOnce()
    {
        var engine = TestKit.FakeManifest(gpuMin: 1, gpuMax: 1, vramMibPerGpu: 20000);
        await using var h = new RuntimeHarness(2, engine);
        await h.Profiles.SaveAsync(new Profile("game", "normal", new Dictionary<string, IReadOnlyList<string>> { ["any"] = ["*"], ["0"] = [] }), CancellationToken.None);
        var lease = await h.AcquireAsync();
        await lease.DisposeAsync();

        await h.Activator.ActivateAsync("game", CancellationToken.None).WaitAsync(TimeSpan.FromSeconds(30));

        Assert.Equal(InstanceState.Stopped, lease.Instance.State);
    }
}

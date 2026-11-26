using ServeurIa.Core.Engines;
using ServeurIa.Core.Profiles;
using ServeurIa.Core.Scheduling;
using ServeurIa.Infrastructure.Profiles;
using ServeurIa.Infrastructure.Settings;
using ServeurIa.Modules.Llm.Engine;
using ServeurIa.Modules.Llm.Http;
using ServeurIa.Tests.Runtime;

namespace ServeurIa.Tests.Llm;

public class ModelRouterTests
{
    private sealed class NoRunningEngines : IEngineSupervisor
    {
        public IReadOnlyCollection<EngineInstance> Instances => [];

        public event Action<EngineEvent>? Events
        {
            add { }
            remove { }
        }

        public Task<EngineInstance> StartAsync(string engineId, string profile, IReadOnlyList<int> gpuIndexes, CancellationToken ct, string? modelId = null) =>
            throw new NotSupportedException();

        public Task StopAsync(EngineInstance instance, TimeSpan grace, CancellationToken ct = default) => throw new NotSupportedException();
    }

    private static EngineManifest Engine(string id, int gpuMin, params string[] models)
    {
        var manifest = TestKit.FakeManifest(id: id, gpuMin: gpuMin, gpuMax: Math.Max(1, gpuMin));
        return manifest with { Models = [.. models.Select(m => new ModelSpec(m, "repo/" + m, "main", new ModelLicense("mit", null), []))] };
    }

    private static (ModelRouter Router, ProfileService Profiles, InMemorySettingsStore Settings) NewRouter(params EngineManifest[] engines)
    {
        var settings = new InMemorySettingsStore();
        var profiles = new ProfileService(settings);
        return (new ModelRouter(new ListCatalog(engines), new NoRunningEngines(), profiles, settings), profiles, settings);
    }

    [Fact]
    public async Task ADeclaredModelRoutesToItsEngineAndNamesTheModelToLoad()
    {
        var (router, _, _) = NewRouter(Engine("strata", 1, "ista-iq3"), Engine("maya", 1, "glm-flash"));

        var route = await router.ResolveAsync("glm-flash", default);

        Assert.Equal(new ModelRoute("glm-flash", "maya", "glm-flash", false), route);
    }

    [Fact]
    public async Task AnUnknownModelIs404WhenEveryEngineDeclaresItsModels()
    {
        var (router, _, _) = NewRouter(Engine("strata", 1, "ista-iq3"));

        var e = await Assert.ThrowsAsync<LlmApiException>(() => router.ResolveAsync("gpt-4", default));

        Assert.Equal(404, e.Status);
        Assert.Equal("model_not_found", e.Code);
    }

    [Fact]
    public async Task AnEngineWithoutDeclaredModelsTakesWhatIsAsked()
    {
        var (router, _, _) = NewRouter(Engine("strata", 1, "ista-iq3"), Engine("open", 0));

        var route = await router.ResolveAsync("anything", default);

        Assert.Equal(new ModelRoute("anything", "open", null, true), route);
    }

    [Fact]
    public async Task ModelsOfEnginesTheProfileForbidsAreNotOffered()
    {
        var (router, profiles, _) = NewRouter(Engine("strata", 1, "ista-iq3"), Engine("maya", 1, "glm-flash"));
        await profiles.SaveAsync(new Profile("game", "game", new Dictionary<string, IReadOnlyList<string>> { ["any"] = ["maya"] }), default);
        await profiles.SetActiveAsync("game", default);

        Assert.Equal(["glm-flash"], (await router.ListAsync(default)).Select(m => m.Id));
        var e = await Assert.ThrowsAsync<LlmApiException>(() => router.ResolveAsync("ista-iq3", default));
        Assert.Equal(404, e.Status);
    }

    [Fact]
    public async Task EnginesThatNeedNoCardAreNeverRestricted()
    {
        var (router, profiles, _) = NewRouter(Engine("cpu", 0, "tiny"));
        await profiles.SaveAsync(new Profile("none", "none", new Dictionary<string, IReadOnlyList<string>> { ["0"] = ["other"] }), default);
        await profiles.SetActiveAsync("none", default);

        Assert.Equal(["tiny"], (await router.ListAsync(default)).Select(m => m.Id));
    }

    [Fact]
    public async Task ADisabledModuleIs503()
    {
        var (router, profiles, _) = NewRouter(Engine("strata", 1, "ista-iq3"));
        await profiles.SetEnabledModulesAsync(["audio"], default);

        var e = await Assert.ThrowsAsync<LlmApiException>(() => router.ListAsync(default));

        Assert.Equal(503, e.Status);
    }

    [Fact]
    public async Task OtherModulesEnginesAreIgnored()
    {
        var audio = Engine("voice", 1, "parakeet") with { Module = "audio" };
        var (router, _, _) = NewRouter(audio, Engine("strata", 1, "ista-iq3"));

        Assert.Equal(["ista-iq3"], (await router.ListAsync(default)).Select(m => m.Id));
    }

    [Fact]
    public async Task AliasesPointToARealModelAndAreListed()
    {
        var (router, _, settings) = NewRouter(Engine("strata", 1, "ista-iq3"));
        await settings.SetAsync(ModelRouter.AliasesKey, new Dictionary<string, string> { ["gpt-4o"] = "ista-iq3", ["dangling"] = "nothing" }, default);

        var route = await router.ResolveAsync("gpt-4o", default);

        Assert.Equal(new ModelRoute("ista-iq3", "strata", "ista-iq3", false), route);
        Assert.Equal(["gpt-4o", "ista-iq3"], (await router.ListAsync(default)).Select(m => m.Id));
        await Assert.ThrowsAsync<LlmApiException>(() => router.ResolveAsync("dangling", default));
    }

    [Fact]
    public async Task NoModelNamedPicksTheFirstAvailable()
    {
        var (router, _, _) = NewRouter(Engine("strata", 1, "b-model", "a-model"));

        Assert.Equal("a-model", (await router.ResolveAsync(null, default)).Model);
        var (empty, _, _) = NewRouter();
        Assert.Equal(503, (await Assert.ThrowsAsync<LlmApiException>(() => empty.ResolveAsync(" ", default))).Status);
    }

    [Fact]
    public async Task TranslationUsesTheCatalogWhenNeitherEngineIsRunning()
    {
        var (router, _, _) = NewRouter(Engine("inkling", 2, "inkling-2-mini"), Engine("maya", 2, "glm-5.3-flash"));

        Assert.Equal("glm-5.3-flash", await router.TranslationModelAsync(default));
    }

    [Fact]
    public async Task ReadyModelRoutingUsesTheLoadedMayaModelBeforeTheConfiguredInklingDefault()
    {
        var (router, profiles, settings) = NewRouter(
            Engine("maya", 2, "another-maya-model", "glm-5.3-flash"), Engine("inkling", 2, "inkling-2-mini"));
        await settings.SetAsync(ModelRouter.DefaultModelKey, "inkling-2-mini", default);
        var maya = new PlacedInstance(Guid.NewGuid(), "maya", "glm-5.3-flash", InstanceState.Ready, [0, 1], 0, 0, 0, 1, DateTimeOffset.UtcNow);

        Assert.Equal(new ModelRoute("glm-5.3-flash", "maya", "glm-5.3-flash", false),
            await router.ResolveReadyAsync([maya], default));
        Assert.Null(await router.ResolveReadyAsync([maya with { State = InstanceState.Starting }], default));
        Assert.Equal("inkling", (await router.ResolveAsync(null, default)).EngineId);

        await profiles.SaveAsync(new Profile("restricted", "normal", new Dictionary<string, IReadOnlyList<string>>
        {
            ["0"] = ["maya"],
            ["1"] = ["inkling"],
        }), default);
        await profiles.SetActiveAsync("restricted", default);

        Assert.Null(await router.ResolveReadyAsync([maya], default));
    }

    [Fact]
    public async Task ConfiguredDefaultLeadsTheCatalogAndRoutesImplicitCalls()
    {
        var (router, profiles, settings) = NewRouter(Engine("maya", 2, "glm-5.3-flash"), Engine("inkling", 2, "inkling-2-mini"));
        await settings.SetAsync(ModelRouter.DefaultModelKey, "inkling-2-mini", default);

        Assert.Equal(["inkling-2-mini", "glm-5.3-flash"], (await router.ListAsync(default)).Select(m => m.Id));
        Assert.Equal("inkling", (await router.ResolveAsync(null, default)).EngineId);
        Assert.Equal("maya", (await router.ResolveAsync("glm-5.3-flash", default)).EngineId);
        Assert.Equal("inkling-2-mini", await router.VisionModelAsync(default));
        Assert.Equal("inkling-2-mini", await router.TranslationModelAsync(default));

        await settings.SetAsync(ModelRouter.TranslationModelKey, "glm-5.3-flash", default);
        Assert.Equal("glm-5.3-flash", await router.TranslationModelAsync(default));

        await profiles.SaveAsync(new Profile("game", "game", new Dictionary<string, IReadOnlyList<string>> { ["any"] = ["maya"] }), default);
        await profiles.SetActiveAsync("game", default);
        Assert.Equal("maya", (await router.ResolveAsync(null, default)).EngineId);
        Assert.Equal("glm-5.3-flash", await router.VisionModelAsync(default));
    }
}

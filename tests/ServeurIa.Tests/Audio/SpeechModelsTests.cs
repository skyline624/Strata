using ServeurIa.Core.Engines;
using ServeurIa.Core.Profiles;
using ServeurIa.Infrastructure.Profiles;
using ServeurIa.Infrastructure.Settings;
using ServeurIa.Modules.Audio;
using ServeurIa.Tests.Runtime;

namespace ServeurIa.Tests.Audio;

public class SpeechModelsTests
{
    private static EngineManifest Engine(string id, int gpus, params string[] models)
    {
        var manifest = TestKit.FakeManifest(id: id, gpuMin: gpus, gpuMax: Math.Max(1, gpus));
        return manifest with
        {
            Module = "audio",
            Models = [.. models.Select(m => new ModelSpec(m, "repo/" + m, "main", new ModelLicense("mit", null), []))],
        };
    }

    private static EngineManifest Voice => Engine("voice", 1, "parakeet-tdt-0.6b-v3", "qwen3-tts-1.7b-base", "qwen3-tts-1.7b-customvoice");

    private static EngineManifest Drama => Engine("drama", 2, "drama-3");

    private static (SpeechModels Models, ProfileService Profiles) New(params EngineManifest[] engines)
    {
        var profiles = new ProfileService(new InMemorySettingsStore());
        return (new SpeechModels(new ListCatalog(engines), profiles), profiles);
    }

    [Theory]
    [InlineData("qwen3-tts", "voice", 24000u)]
    [InlineData("qwen3-tts-1.7b-base", "voice", 24000u)]
    [InlineData("QWEN3-TTS", "voice", 24000u)]
    [InlineData("drama-3", "drama", 44100u)]
    public async Task ANamedModelRoutesToItsEngineAndSampleRate(string model, string engine, uint rate)
    {
        var (models, _) = New(Drama, Voice);

        var route = await models.ResolveAsync(model, default);

        Assert.Equal(engine, route.Model.EngineId);
        Assert.Equal(rate, route.Model.SampleRate);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("tts-1")]
    [InlineData("kokoro")]
    public async Task AnAbsentOrUnknownModelKeepsTodaysBehavior(string? model)
    {
        // Even with only the voice engine, and even when its manifest declares no model at all.
        var (models, _) = New(Engine("voice", 1));

        var route = await models.ResolveAsync(model, default);

        Assert.Equal(SpeechModels.Qwen, route.Model);
        Assert.Null(route.ModelId);
    }

    [Fact]
    public async Task DramaLoadsItsDeclaredModelAndQwenLeavesTheChoiceToTheEngine()
    {
        var (models, _) = New(Voice, Drama);

        Assert.Equal("drama-3", (await models.ResolveAsync("drama-3", default)).ModelId);
        Assert.Null((await models.ResolveAsync("qwen3-tts", default)).ModelId);
    }

    [Fact]
    public async Task OnlyDeclaredFamiliesAreListedWithTheirCapabilities()
    {
        var (models, _) = New(Voice, Drama);

        var all = await models.ListAsync(default);

        Assert.Equal(["qwen3-tts", "drama-3"], all.Select(m => m.Id));
        var drama = all[1];
        Assert.True(drama.Cloning);
        Assert.False(drama.BuiltinVoices);
        Assert.False(drama.Instructions);
        Assert.True(all[0].BuiltinVoices && all[0].Instructions);
        // parakeet is not a speech model
        Assert.Equal(["qwen3-tts"], (await New(Voice).Models.ListAsync(default)).Select(m => m.Id));
    }

    [Fact]
    public async Task DramaIsRefusedWhenNotInstalledOrForbiddenByTheProfile()
    {
        var (without, _) = New(Voice);
        Assert.Equal(503, (await Assert.ThrowsAsync<AudioException>(() => without.ResolveAsync("drama-3", default))).Status);

        var (models, profiles) = New(Voice, Drama);
        await profiles.SaveAsync(new Profile("game", "game", new Dictionary<string, IReadOnlyList<string>> { ["any"] = ["voice"] }), default);
        await profiles.SetActiveAsync("game", default);

        Assert.Equal(["qwen3-tts"], (await models.ListAsync(default)).Select(m => m.Id));
        Assert.Equal(503, (await Assert.ThrowsAsync<AudioException>(() => models.ResolveAsync("drama-3", default))).Status);
    }

    [Fact]
    public async Task ADisabledModuleIs503()
    {
        var (models, profiles) = New(Voice);
        await profiles.SetEnabledModulesAsync(["llm"], default);

        Assert.Equal(503, (await Assert.ThrowsAsync<AudioException>(() => models.ListAsync(default))).Status);
    }
}

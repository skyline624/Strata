using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Modules.Llm.Engine;
using ServeurIa.Modules.Llm.LibreTranslate;

namespace ServeurIa.Tests.Llm;

/// <summary>The LibreTranslate API SillyTavern calls, translating through the FakeEngine (which echoes, or answers what a <c>&lt;reply&gt;</c> directive says).</summary>
public class LibreTranslateTests
{
    private const string Translate = "/libretranslate/translate";

    private static async Task<JsonElement> JsonAsync(HttpResponseMessage response, HttpStatusCode status = HttpStatusCode.OK)
    {
        Assert.Equal(status, response.StatusCode);
        return LlmBrain.Parse(await response.Content.ReadAsStringAsync());
    }

    private static Task<HttpResponseMessage> PostAsync(HttpClient http, object body, string path = Translate) => http.PostAsJsonAsync(path, body);

    [Theory]
    [InlineData(Translate)]
    [InlineData("/libretranslate")]
    [InlineData("/v1/traductions/libre")]
    public async Task TheKeyInTheBodyIsEnoughAndTheAnswerIsTranslatedText(string path)
    {
        using var brain = new LlmBrain();
        var key = await brain.KeyAsync("llm");
        using var anonymous = brain.Http(); // no header at all: this is how SillyTavern calls

        // What SillyTavern sends: source auto, format text, the key as api_key.
        var body = await JsonAsync(await PostAsync(anonymous, new { q = "Hello <reply>Bonjour le monde</reply>", source = "auto", target = "fr", format = "text", api_key = key }, path));

        Assert.Equal("Bonjour le monde", body.GetProperty("translatedText").GetString());
    }

    [Fact]
    public async Task TheKeyCanAlsoComeFromAFormTheQueryOrTheHeaders()
    {
        using var brain = new LlmBrain();
        var key = await brain.KeyAsync("llm");
        using var anonymous = brain.Http();
        var form = new Dictionary<string, string> { ["q"] = "Hi <reply>Salut</reply>", ["source"] = "en", ["target"] = "fr", ["api_key"] = key };

        var fromForm = await JsonAsync(await anonymous.PostAsync(Translate, new FormUrlEncodedContent(form)));
        Assert.Equal("Salut", fromForm.GetProperty("translatedText").GetString());

        var fromQuery = await JsonAsync(await anonymous.PostAsJsonAsync($"{Translate}?api_key={key}", new { q = "Hi <reply>Salut</reply>", source = "en", target = "fr" }));
        Assert.Equal("Salut", fromQuery.GetProperty("translatedText").GetString());

        using var bearer = brain.Http(key);
        var fromHeader = await JsonAsync(await PostAsync(bearer, new { q = "Hi <reply>Salut</reply>", source = "en", target = "fr" }));
        Assert.Equal("Salut", fromHeader.GetProperty("translatedText").GetString());

        var languages = await JsonAsync(await anonymous.GetAsync($"/libretranslate/languages?api_key={key}"));
        Assert.Equal(LibreLanguages.Names.Count, languages.GetArrayLength());
    }

    [Fact]
    public async Task AccessErrorsAreInTheLibreTranslateFormat()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        var audioKey = await brain.Factory.CreateKeyAsync(admin, "audio");
        using var anonymous = brain.Http();
        var request = new { q = "Hi", source = "en", target = "fr" };

        var noKey = await JsonAsync(await PostAsync(anonymous, request), HttpStatusCode.Unauthorized);
        Assert.Equal(JsonValueKind.String, noKey.GetProperty("error").ValueKind);

        var emptyKey = await JsonAsync(await PostAsync(anonymous, new { q = "Hi", source = "en", target = "fr", api_key = "" }), HttpStatusCode.Unauthorized);
        Assert.Equal(JsonValueKind.String, emptyKey.GetProperty("error").ValueKind);

        var wrongKey = await JsonAsync(await PostAsync(anonymous, new { q = "Hi", source = "en", target = "fr", api_key = "sia_" + new string('z', 32) }, "/v1/traductions/libre"), HttpStatusCode.Unauthorized);
        Assert.Equal(JsonValueKind.String, wrongKey.GetProperty("error").ValueKind);

        var wrongScope = await JsonAsync(await PostAsync(anonymous, new { q = "Hi", source = "en", target = "fr", api_key = audioKey }), HttpStatusCode.Forbidden);
        Assert.Contains("not allowed", wrongScope.GetProperty("error").GetString());
        Assert.Equal(HttpStatusCode.Forbidden, (await anonymous.GetAsync($"/libretranslate/languages?api_key={audioKey}")).StatusCode);
    }

    [Theory]
    [InlineData("/libretranslate/languages")]
    [InlineData("/v1/traductions/libre/languages")]
    public async Task LanguagesListsEveryLanguageWithItsTargets(string path)
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        var languages = await JsonAsync(await http.GetAsync(path));

        Assert.Equal(50, languages.GetArrayLength());
        var pt = languages.EnumerateArray().Single(l => l.GetProperty("code").GetString() == "pt-BR");
        Assert.Equal("Brazilian Portuguese", pt.GetProperty("name").GetString());
        Assert.Equal(50, pt.GetProperty("targets").GetArrayLength());
        Assert.Contains(languages.EnumerateArray(), l => l.GetProperty("code").GetString() == "fr");
    }

    [Fact]
    public async Task ABatchOfTextsComesBackAsAnArray()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        var body = await JsonAsync(await PostAsync(http, new { q = new[] { "a <reply>un</reply>", "", "b <reply>deux</reply>" }, source = "en", target = "fr" }));

        Assert.Equal(["un", "", "deux"], body.GetProperty("translatedText").EnumerateArray().Select(t => t.GetString()));
    }

    [Fact]
    public async Task ATextAlreadyInTheTargetLanguageNeverReachesTheModel()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));
        const string French = "Le chat est sur la table et il est tres bien installe.";

        var body = await JsonAsync(await PostAsync(http, new { q = French, source = "auto", target = "fr" }));
        var same = await JsonAsync(await PostAsync(http, new { q = "anything", source = "fr", target = "fr-FR" }));

        Assert.Equal(French, body.GetProperty("translatedText").GetString());
        Assert.Equal("anything", same.GetProperty("translatedText").GetString());
        Assert.Empty(brain.Scheduler.Snapshot.Instances); // no engine was even started
    }

    [Fact]
    public async Task EachParagraphIsTranslatedAloneAndTheLineBreaksKept()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        var body = await JsonAsync(await PostAsync(http, new { q = "one <reply>un</reply>\n\ntwo <reply>deux</reply>\n", source = "en", target = "fr" }));

        // Each paragraph gets its own reply; in one call the engine would have answered "un" for the whole text.
        Assert.Equal("un\n\ndeux\n", body.GetProperty("translatedText").GetString());
    }

    [Theory]
    [InlineData("text", false)]
    [InlineData("html", true)]
    public async Task TheModelGetsTheTranslationPromptAtLowTemperatureWithoutReasoning(string format, bool html)
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        // [fake:request] makes the engine answer with what it received. Target English from French: no retry for a wrong language.
        var body = await JsonAsync(await PostAsync(http, new { q = "[fake:request]", source = "fr", target = "en", format }));
        var seen = LlmBrain.Parse(body.GetProperty("translatedText").GetString()!);

        Assert.Equal(0.2, seen.GetProperty("temperature").GetDouble(), 3);
        Assert.Equal("none", seen.GetProperty("reasoning").GetString());
        var system = seen.GetProperty("system").GetString()!;
        Assert.Contains("You are a translation engine. Translate the user's message into English. The source language is French.", system, StringComparison.Ordinal);
        Assert.Contains("<text_to_translate>", system, StringComparison.Ordinal);
        Assert.Equal(html, system.Contains("The message is HTML", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("""{"source":"en","target":"fr"}""", "Invalid request: missing q parameter")]
    [InlineData("""{"q":"   ","source":"en","target":"fr"}""", "Invalid request: missing q parameter")]
    [InlineData("""{"q":"hi","source":"en"}""", "Invalid request: missing target parameter")]
    [InlineData("""{"q":"hi","source":"en","target":"xx"}""", "xx is not supported")]
    [InlineData("""{"q":"hi","source":"klingon","target":"fr"}""", "klingon is not supported")]
    [InlineData("""{"q":"hi","source":"en","target":"fr","format":"pdf"}""", "pdf format is not supported")]
    [InlineData("""[1]""", "Invalid request: a JSON object is expected")]
    public async Task InvalidRequestsAre400WithAnErrorString(string json, string message)
    {
        using var brain = new LlmBrain();
        var key = await brain.KeyAsync("llm");
        using var http = brain.Http(key);

        using var response = await http.PostAsync(Translate, new StringContent(json, System.Text.Encoding.UTF8, "application/json"));

        Assert.Equal(message, (await JsonAsync(response, HttpStatusCode.BadRequest)).GetProperty("error").GetString());
    }

    [Fact]
    public async Task ATextOverTheLimitIsRefused()
    {
        using var brain = new LlmBrain();
        using var http = brain.Http(await brain.KeyAsync("llm"));

        var error = await JsonAsync(await PostAsync(http, new { q = new string('a', LibreTranslator.MaxChars + 1), source = "en", target = "fr" }), HttpStatusCode.BadRequest);

        Assert.Contains("exceeds text limit (20000)", error.GetProperty("error").GetString());
    }

    [Fact]
    public async Task TheTranslationModelSettingWinsOverTheRunningModel()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        using var http = brain.Http(await brain.Factory.CreateKeyAsync(admin, "llm"));
        var router = brain.Factory.Services.GetRequiredService<ModelRouter>();
        Assert.Null(await router.TranslationModelAsync(default)); // nothing runs, no Strata here

        await JsonAsync(await PostAsync(http, new { q = "x <reply>y</reply>", source = "en", target = "fr" }));
        Assert.Equal("fake-llm", await router.TranslationModelAsync(default)); // the running one

        Assert.Equal(HttpStatusCode.OK, (await admin.PutAsJsonAsync("/api/llm/settings", new { translationModel = "no-such-model" })).StatusCode);
        var missing = await JsonAsync(await PostAsync(http, new { q = "x", source = "en", target = "fr" }), HttpStatusCode.NotFound);
        Assert.Contains("no-such-model", missing.GetProperty("error").GetString());

        Assert.Equal(HttpStatusCode.OK, (await admin.PutAsJsonAsync("/api/llm/settings", new { translationModel = "" })).StatusCode);
        Assert.Equal("fake-llm", await router.TranslationModelAsync(default));
    }

    [Theory]
    [InlineData("zh-CN", "zh")]
    [InlineData("zh_TW", "zt")]
    [InlineData("PT-br", "pt-BR")]
    [InlineData("pt-PT", "pt")]
    [InlineData("EN", "en")]
    [InlineData("en-GB", "en")]
    [InlineData("no", "nb")]
    [InlineData(" fr ", "fr")]
    [InlineData("xx", null)]
    public void LanguageCodesAreResolvedTheWayClientsSpellThem(string sent, string? code) =>
        Assert.Equal(code, LibreLanguages.Resolve(sent));

    [Fact]
    public void LanguageDetectionIsCautiousAndFindsTheCommonOnes()
    {
        Assert.Equal("fr", LibreLanguages.Detect("Le chat est sur la table et il est tres bien."));
        Assert.Equal("en", LibreLanguages.Detect("The cat is on the table and it is very well."));
        Assert.Equal("fr", LibreLanguages.Detect("Où est la gare ? Elle est près de l'église et de la mairie."));
        Assert.Null(LibreLanguages.Detect("Bonjour"));
        Assert.Null(LibreLanguages.Detect("*smiles*"));
        Assert.Equal("zh", LibreLanguages.Base("zt"));
        Assert.Equal("pt", LibreLanguages.Base("pt-BR"));
    }

    [Theory]
    [InlineData("<think>hmm</think>Bonjour", "Bonjour")]
    [InlineData("hmm</think>\nBonjour", "Bonjour")]
    [InlineData("<think>never closed", "")]
    [InlineData("<text_to_translate>\nBonjour\n</text_to_translate>", "Bonjour")]
    [InlineData("\"Bonjour\"", "Bonjour")]
    [InlineData("«Bonjour»", "Bonjour")]
    [InlineData("\"Bonjour\" dit-il \"salut\"", "\"Bonjour\" dit-il \"salut\"")]
    [InlineData("```\nBonjour\n```", "Bonjour")]
    public void ModelAnswersAreCleaned(string raw, string expected) => Assert.Equal(expected, LibreTranslator.Clean(raw, "Hello"));

    [Fact]
    public void QuotesAndFencesTheOriginalHadAreKept()
    {
        Assert.Equal("\"Bonjour\"", LibreTranslator.Clean("\"Bonjour\"", "\"Hello\""));
        Assert.Equal("```\ncode\n```", LibreTranslator.Clean("```\ncode\n```", "```\ncode\n```"));
        Assert.Equal(257, LibreTranslator.MaxOutputTokens("a"));
        Assert.Equal(16_384, LibreTranslator.MaxOutputTokens(new string('a', 20_000)));
        Assert.Equal((int)(1000 * 1.5) + 256, LibreTranslator.MaxOutputTokens(new string('a', 1000)));
    }
}

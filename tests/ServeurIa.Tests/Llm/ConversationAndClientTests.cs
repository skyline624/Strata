using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Llm;
using ServeurIa.Tests.Brain;

namespace ServeurIa.Tests.Llm;

public class ConversationAndClientTests
{
    [Fact]
    public async Task GuidedConversationsRestoreThePromptInstructionsOnReopen()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        var created = await CreateAsync(admin, new { guidePrompt = true, title = "Atelier" });
        var id = created.GetProperty("id").GetGuid();
        var detail = await admin.GetFromJsonAsync<JsonElement>($"/api/llm/conversations/{id}");
        Assert.Equal("system", detail.GetProperty("messages")[0].GetProperty("role").GetString());
        Assert.Equal(HttpStatusCode.Created, (await admin.PostAsJsonAsync($"/api/llm/conversations/{id}/messages",
            new { role = "user", content = "Un paysage.", images = Array.Empty<string>() })).StatusCode);
    }

    [Fact]
    public async Task TranslationRequiresASupportedTargetAndNonEmptyText()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        var languages = await admin.GetFromJsonAsync<string[]>("/api/llm/translations/languages");
        Assert.Contains("fr", languages!);
        foreach (var body in new[] { new { text = "Bonjour", target = "invented" }, new { text = " ", target = "fr" } })
        {
            using var response = await admin.PostAsJsonAsync("/api/llm/translations", body);
            Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        }
    }

    private static async Task<JsonElement> CreateAsync(HttpClient client, object body)
    {
        var response = await client.PostAsJsonAsync("/api/llm/conversations", body);
        Assert.Equal(HttpStatusCode.Created, response.StatusCode);
        return await BrainFactory.Json(response);
    }

    [Fact]
    public async Task AConversationKeepsItsMessagesInOrderAndTitlesItselfFromTheFirstQuestion()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();

        var created = await CreateAsync(admin, new { model = "fake-llm" });
        var id = created.GetProperty("id").GetGuid();
        Assert.Equal("", created.GetProperty("title").GetString());

        var png = "data:image/png;base64,iVBORw0KGgo=";
        Assert.Equal(HttpStatusCode.Created, (await admin.PostAsJsonAsync($"/api/llm/conversations/{id}/messages", new { role = "user", content = "What is\nthis picture?", images = new[] { png } })).StatusCode);
        Assert.Equal(HttpStatusCode.Created, (await admin.PostAsJsonAsync($"/api/llm/conversations/{id}/messages", new { role = "assistant", content = "A pixel.", reasoning = "looking" })).StatusCode);

        var detail = await BrainFactory.Json(await admin.GetAsync($"/api/llm/conversations/{id}"));
        Assert.Equal("What is", detail.GetProperty("title").GetString());
        var messages = detail.GetProperty("messages").EnumerateArray().ToList();
        Assert.Equal(["user", "assistant"], messages.Select(m => m.GetProperty("role").GetString()));
        Assert.Equal(png, messages[0].GetProperty("images")[0].GetString());
        Assert.Equal("looking", messages[1].GetProperty("reasoning").GetString());
        Assert.Equal(0, messages[1].GetProperty("images").GetArrayLength());
    }

    [Fact]
    public async Task ListIsNewestActivityFirstAndRenameDeleteWork()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        var first = (await CreateAsync(admin, new { title = "first" })).GetProperty("id").GetGuid();
        var second = (await CreateAsync(admin, new { title = "second" })).GetProperty("id").GetGuid();
        await Task.Delay(5);
        await admin.PostAsJsonAsync($"/api/llm/conversations/{first}/messages", new { role = "user", content = "bump" });

        var list = await admin.GetFromJsonAsync<JsonElement>("/api/llm/conversations");
        Assert.Equal(["first", "second"], list.EnumerateArray().Select(c => c.GetProperty("title").GetString()));

        var renamed = await admin.PatchAsJsonAsync($"/api/llm/conversations/{second}", new { title = "renamed", model = "fake-llm" });
        Assert.Equal("renamed", (await BrainFactory.Json(renamed)).GetProperty("title").GetString());

        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/llm/conversations/{first}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.GetAsync($"/api/llm/conversations/{first}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await admin.DeleteAsync($"/api/llm/conversations/{first}")).StatusCode);
        Assert.Equal(1, (await admin.GetFromJsonAsync<JsonElement>("/api/llm/conversations")).GetArrayLength());
    }

    [Fact]
    public async Task AccountsNeverSeeEachOthersConversations()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        await factory.CreateAccountAsync(admin, "alice");
        using var alice = await factory.LoginAsync("alice");
        var mine = (await CreateAsync(admin, new { title = "admin only" })).GetProperty("id").GetGuid();

        Assert.Equal(0, (await alice.GetFromJsonAsync<JsonElement>("/api/llm/conversations")).GetArrayLength());
        Assert.Equal(HttpStatusCode.NotFound, (await alice.GetAsync($"/api/llm/conversations/{mine}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await alice.DeleteAsync($"/api/llm/conversations/{mine}")).StatusCode);
        Assert.Equal(HttpStatusCode.NotFound, (await alice.PostAsJsonAsync($"/api/llm/conversations/{mine}/messages", new { role = "user", content = "hi" })).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await admin.GetAsync($"/api/llm/conversations/{mine}")).StatusCode);
    }

    [Fact]
    public async Task InvalidMessagesAreRejected()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        var id = (await CreateAsync(admin, new { })).GetProperty("id").GetGuid();
        var url = $"/api/llm/conversations/{id}/messages";

        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync(url, new { role = "system", content = "x" })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync(url, new { role = "user", content = "" })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync(url, new { role = "user", content = "x", images = new[] { "https://evil.test/a.png" } })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync(url, new { role = "user", content = "x", images = Enumerable.Repeat("data:image/png;base64,AA==", 9) })).StatusCode);
    }

    [Fact]
    public async Task ConversationsNeedTheLlmScopeOrTheConsole()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        using var llm = factory.KeyClient(await factory.CreateKeyAsync(admin, "llm"));
        using var audio = factory.KeyClient(await factory.CreateKeyAsync(admin, "audio"));
        using var anonymous = factory.NewClient();

        Assert.Equal(HttpStatusCode.OK, (await llm.GetAsync("/api/llm/conversations")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await audio.GetAsync("/api/llm/conversations")).StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await anonymous.GetAsync("/api/llm/conversations")).StatusCode);
    }

    [Fact]
    public async Task TheConsoleChatsThroughTheOpenAiRouteWithItsCookie()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();

        var response = await admin.PostAsJsonAsync("/v1/chat/completions", new { model = "fake-llm", messages = new[] { new { role = "user", content = "from the console" } } });

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("echo: from the console", (await BrainFactory.Json(response)).GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString());
    }

    [Fact]
    public async Task OtherModulesCallTheLlmThroughTheInProcessClientAndFreeTheLease()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        var account = await brain.Factory.AccountIdAsync("admin");
        await using var scope = brain.Factory.Services.CreateAsyncScope();
        var client = scope.ServiceProvider.GetRequiredService<ILlmClient>();

        var text = string.Concat(await client.CompleteAsync(account, null, [("system", "be brief"), ("user", "summarize this")]).ToListAsync());

        Assert.Equal("echo: summarize this", text);
        Assert.True(await brain.WaitUntilLeasesAreFreeAsync());
        await Assert.ThrowsAsync<ServeurIa.Modules.Llm.Http.LlmApiException>(async () => await client.CompleteAsync(account, "nope", [("user", "x")]).ToListAsync());
    }

    [Fact]
    public async Task AnImageOnTheWebIsFetchedAndSentToTheEngine()
    {
        var fetched = new List<Uri>();
        using var brain = new LlmBrain(configure: s => s.AddSingleton<ServeurIa.Core.Web.IWebFetcher>(new StubFetcher(r =>
        {
            fetched.Add(r.RequestUri!);
            return new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent([1, 2, 3]) { Headers = { ContentType = new("image/jpeg") } } };
        })));
        using var http = brain.Http(await brain.KeyAsync("llm"));
        var body = new { model = "fake-llm", messages = new[] { new { role = "user", content = (object)new object[] { new { type = "text", text = "see" }, new { type = "image_url", image_url = new { url = "https://images.test/cat.jpg" } } } } } };

        using var response = await LlmBrain.PostAsync(http, "/v1/chat/completions", body);

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal(new Uri("https://images.test/cat.jpg"), Assert.Single(fetched));
    }

    [Fact]
    public async Task AToolCapableCompletionReturnsTheCallsTheModelMade()
    {
        using var brain = new LlmBrain();
        using var admin = await brain.Factory.AdminAsync();
        var account = await brain.Factory.AccountIdAsync("admin");
        await using var scope = brain.Factory.Services.CreateAsyncScope();
        var client = scope.ServiceProvider.GetRequiredService<ILlmClient>();
        LlmTool[] tools = [new("lookup", "Find a fact.", """{"type":"object","properties":{"q":{"type":"string"}}}"""), new("other", "Not called.")];

        var called = await client.ChatAsync(account, null, [new LlmMessage("system", "be brief"), new LlmMessage("user", "please call:lookup now")], tools, toolChoice: "auto");
        var call = Assert.Single(called.ToolCalls);
        var continued = await client.ChatAsync(
            account,
            null,
            [
                new LlmMessage("user", "please call:lookup now"),
                new LlmMessage("assistant", "", [call]),
                new LlmMessage("tool", "found: 42", ToolCallId: call.Id),
                new LlmMessage("user", "thanks, what was it"),
            ],
            tools);
        var plain = await client.ChatAsync(account, null, [new LlmMessage("user", "just talk")], tools, maxTokens: 50, options: new LlmOptions { Json = true, ReasoningOff = true });

        Assert.Equal("tool_calls", called.FinishReason);
        Assert.Equal(("call_0", "lookup", "{}"), (call.Id, call.Name, call.ArgumentsJson));
        Assert.StartsWith("echo:", called.Text, StringComparison.Ordinal);
        Assert.Equal("stop", continued.FinishReason);
        Assert.Empty(continued.ToolCalls);
        Assert.Equal("echo: thanks, what was it", continued.Text);
        Assert.Equal("stop", plain.FinishReason);
        Assert.Empty(plain.ToolCalls);
        Assert.True(await brain.WaitUntilLeasesAreFreeAsync());
    }
}

internal static class PatchExtensions
{
    public static Task<HttpResponseMessage> PatchAsJsonAsync(this HttpClient client, string path, object body) =>
        client.PatchAsync(path, JsonContent.Create(body));
}

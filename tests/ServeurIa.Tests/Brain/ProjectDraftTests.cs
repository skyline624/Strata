using System.Net;
using System.Net.Http.Json;
using System.Text.Json;

namespace ServeurIa.Tests.Brain;

public class ProjectDraftTests
{
    [Fact]
    public async Task DraftsSurviveLoginAndRejectCrossAccountOrStaleWrites()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        await factory.CreateAccountAsync(admin, "alice");
        using var alice = await factory.LoginAsync("alice");
        var accountId = await factory.AccountIdAsync("alice");
        const string url = "/api/video/drafts/montage";
        var body = new { accountId, revision = 0, content = new { title = "Premier plan" } };
        Assert.Equal(HttpStatusCode.OK, (await alice.PutAsJsonAsync(url, body)).StatusCode);
        Assert.Equal(HttpStatusCode.Conflict, (await alice.PutAsJsonAsync(url, body)).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await admin.PutAsJsonAsync(url, body)).StatusCode);
        Assert.Equal(0, (await admin.GetFromJsonAsync<JsonElement>(url)).GetProperty("revision").GetInt64());
        using var next = await factory.LoginAsync("alice");
        var loaded = await next.GetFromJsonAsync<JsonElement>(url);
        Assert.Equal("Premier plan", loaded.GetProperty("content").GetProperty("title").GetString());
        var update = body with { revision = 1 };
        Assert.Equal(HttpStatusCode.OK, (await next.PutAsJsonAsync(url, update)).StatusCode);
    }
}

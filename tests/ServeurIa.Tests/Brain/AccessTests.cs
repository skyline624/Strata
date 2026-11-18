using System.Net;
using System.Net.Http.Json;
using System.Security.Cryptography;
using System.Text;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Access;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Tests.Brain;

public class AccessTests
{
    [Fact]
    public async Task SetupCreatesTheFirstAdminOnceThenReturnsConflict()
    {
        using var factory = new BrainFactory();
        using var client = factory.NewClient();

        Assert.True((await client.GetFromJsonAsync<System.Text.Json.JsonElement>("/api/setup/state")).GetProperty("needsAdmin").GetBoolean());

        var first = await client.PostAsJsonAsync("/api/setup/admin", new { userName = "boss", password = BrainFactory.Password });
        Assert.Equal(HttpStatusCode.Created, first.StatusCode);
        Assert.Equal("Admin", (await BrainFactory.Json(first)).GetProperty("role").GetString());

        var second = await client.PostAsJsonAsync("/api/setup/admin", new { userName = "other", password = BrainFactory.Password });
        Assert.Equal(HttpStatusCode.Conflict, second.StatusCode);
        Assert.Equal("application/problem+json", second.Content.Headers.ContentType?.MediaType);
        Assert.False((await client.GetFromJsonAsync<System.Text.Json.JsonElement>("/api/setup/state")).GetProperty("needsAdmin").GetBoolean());
    }

    [Fact]
    public async Task SetupRejectsAShortPassword()
    {
        using var factory = new BrainFactory();
        using var client = factory.NewClient();

        var response = await client.PostAsJsonAsync("/api/setup/admin", new { userName = "boss", password = "short" });

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
    }

    [Fact]
    public async Task LoginMeLogout()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync("boss");

        var me = await admin.GetAsync("/api/auth/me");
        Assert.Equal(HttpStatusCode.OK, me.StatusCode);
        var body = await BrainFactory.Json(me);
        Assert.Equal("boss", body.GetProperty("userName").GetString());
        Assert.Equal("console", body.GetProperty("via").GetString());

        Assert.Equal(HttpStatusCode.NoContent, (await admin.PostAsync("/api/auth/logout", null)).StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await admin.GetAsync("/api/auth/me")).StatusCode);
    }

    [Fact]
    public async Task WrongPasswordAndUnknownUserAreUnauthorized()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync("boss");
        using var client = factory.NewClient();

        var wrong = await client.PostAsJsonAsync("/api/auth/login", new { userName = "boss", password = "not the password" });
        var unknown = await client.PostAsJsonAsync("/api/auth/login", new { userName = "nobody", password = BrainFactory.Password });

        Assert.Equal(HttpStatusCode.Unauthorized, wrong.StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, unknown.StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await client.GetAsync("/api/auth/me")).StatusCode);
    }

    [Theory]
    [InlineData("/api/auth/me")]
    [InlineData("/api/accounts")]
    [InlineData("/api/keys")]
    [InlineData("/api/tasks")]
    [InlineData("/api/models")]
    [InlineData("/api/test/llm")]
    public async Task ApiRoutesNeedACredential(string path)
    {
        using var factory = new BrainFactory();
        using var client = factory.NewClient();

        Assert.Equal(HttpStatusCode.Unauthorized, (await client.GetAsync(path)).StatusCode);
    }

    [Fact]
    public async Task OpenApiDocumentIsPublic()
    {
        using var factory = new BrainFactory();
        using var client = factory.NewClient();

        var response = await client.GetAsync("/openapi/v1.json");

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Contains("/api/keys", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task CookieRequestsNeedTheCsrfHeaderOnUnsafeMethods()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        var payload = new { name = "k", scopes = new[] { "llm" } };

        var csrf = admin.DefaultRequestHeaders.GetValues("X-CSRF").Single();
        admin.DefaultRequestHeaders.Remove("X-CSRF");
        var without = await admin.PostAsJsonAsync("/api/keys", payload);
        admin.DefaultRequestHeaders.Add("X-CSRF", "not-a-valid-token");
        var wrong = await admin.PostAsJsonAsync("/api/keys", payload);
        admin.DefaultRequestHeaders.Remove("X-CSRF");
        admin.DefaultRequestHeaders.Add("X-CSRF", csrf);
        var with = await admin.PostAsJsonAsync("/api/keys", payload);

        Assert.Equal(HttpStatusCode.Forbidden, without.StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, wrong.StatusCode);
        Assert.Equal(HttpStatusCode.Created, with.StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await admin.GetAsync("/api/keys")).StatusCode);
    }

    [Fact]
    public async Task AdminManagesAccountsAndADisabledAccountLosesAccess()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync("boss");
        var aliceId = await factory.CreateAccountAsync(admin, "alice");
        using var alice = await factory.LoginAsync("alice");

        var duplicate = await admin.PostAsJsonAsync("/api/accounts", new { userName = "ALICE", password = BrainFactory.Password });
        Assert.Equal(HttpStatusCode.Conflict, duplicate.StatusCode);
        Assert.Equal(2, (await admin.GetFromJsonAsync<System.Text.Json.JsonElement>("/api/accounts")).GetArrayLength());
        Assert.Equal(HttpStatusCode.Forbidden, (await alice.GetAsync("/api/accounts")).StatusCode);

        var disable = await admin.PutAsJsonAsync($"/api/accounts/{aliceId}", new { disabled = true });
        Assert.Equal(HttpStatusCode.OK, disable.StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await alice.GetAsync("/api/auth/me")).StatusCode);
        using var again = factory.NewClient();
        Assert.Equal(HttpStatusCode.Unauthorized, (await again.PostAsJsonAsync("/api/auth/login", new { userName = "alice", password = BrainFactory.Password })).StatusCode);

        var me = await factory.AccountIdAsync("boss");
        Assert.Equal(HttpStatusCode.Conflict, (await admin.DeleteAsync($"/api/accounts/{me}")).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await admin.DeleteAsync($"/api/accounts/{aliceId}")).StatusCode);
    }

    [Fact]
    public async Task KeyCreationReturnsTheSecretOnceAndStoresOnlyItsHash()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();

        var created = await BrainFactory.Json(await admin.PostAsJsonAsync("/api/keys", new { name = "ci", scopes = new[] { "llm", "audio" } }));
        var secret = created.GetProperty("secret").GetString()!;

        Assert.Matches("^sia_[0-9A-Za-z]{32}$", secret);
        Assert.Equal(secret[..8], created.GetProperty("key").GetProperty("prefix").GetString());
        var list = await admin.GetStringAsync("/api/keys");
        Assert.DoesNotContain(secret, list);
        Assert.DoesNotContain("secret", list);

        await using var scope = factory.Services.CreateAsyncScope();
        var stored = await scope.ServiceProvider.GetRequiredService<BrainDbContext>().ApiKeys.SingleAsync();
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(secret))), stored.Hash);
        Assert.NotEqual(secret, stored.Hash);
        Assert.Equal(["llm", "audio"], stored.Scopes);
    }

    [Fact]
    public async Task KeyCreationValidatesScopes()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        await factory.CreateAccountAsync(admin, "alice");
        using var alice = await factory.LoginAsync("alice");

        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/keys", new { name = "x", scopes = new[] { "bogus" } })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await admin.PostAsJsonAsync("/api/keys", new { name = "x", scopes = Array.Empty<string>() })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, (await alice.PostAsJsonAsync("/api/keys", new { name = "x", scopes = new[] { "admin" } })).StatusCode);
        Assert.Equal(HttpStatusCode.Created, (await alice.PostAsJsonAsync("/api/keys", new { name = "x", scopes = new[] { "llm" } })).StatusCode);
    }

    [Fact]
    public async Task BearerAndXApiKeyAreBothAccepted()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        var secret = await factory.CreateKeyAsync(admin, "admin");

        using var bearer = factory.KeyClient(secret);
        using var header = factory.KeyClient(secret, bearer: false);

        Assert.Equal(HttpStatusCode.OK, (await bearer.GetAsync("/api/accounts")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await header.GetAsync("/api/accounts")).StatusCode);
        var me = await BrainFactory.Json(await bearer.GetAsync("/api/auth/me"));
        Assert.Equal("apikey", me.GetProperty("via").GetString());
    }

    [Fact]
    public async Task KeyRequestsDoNotNeedCsrf()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        var secret = await factory.CreateKeyAsync(admin, "admin");
        using var key = factory.KeyClient(secret);

        var response = await key.PostAsJsonAsync("/api/accounts", new { userName = "carol", password = BrainFactory.Password });

        Assert.Equal(HttpStatusCode.Created, response.StatusCode);
    }

    [Fact]
    public async Task RevokedAndUnknownKeysAreRefused()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        var created = await BrainFactory.Json(await admin.PostAsJsonAsync("/api/keys", new { name = "ci", scopes = new[] { "llm" } }));
        var secret = created.GetProperty("secret").GetString()!;
        using var key = factory.KeyClient(secret);
        Assert.Equal(HttpStatusCode.OK, (await key.GetAsync("/api/test/llm")).StatusCode);

        var revoke = await admin.DeleteAsync($"/api/keys/{created.GetProperty("key").GetProperty("id").GetGuid()}");

        Assert.Equal(HttpStatusCode.NoContent, revoke.StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await key.GetAsync("/api/test/llm")).StatusCode);
        using var unknown = factory.KeyClient("sia_" + new string('x', 32));
        Assert.Equal(HttpStatusCode.Unauthorized, (await unknown.GetAsync("/api/test/llm")).StatusCode);
    }

    [Fact]
    public async Task AKeyOnlyReachesRoutesOfItsOwnScope()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        using var llm = factory.KeyClient(await factory.CreateKeyAsync(admin, "llm"));
        using var audio = factory.KeyClient(await factory.CreateKeyAsync(admin, "audio"));
        using var adminKey = factory.KeyClient(await factory.CreateKeyAsync(admin, "admin"));

        Assert.Equal(HttpStatusCode.OK, (await llm.GetAsync("/api/test/llm")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await llm.GetAsync("/api/test/audio")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await llm.GetAsync("/api/test/admin")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await audio.GetAsync("/api/test/audio")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await audio.GetAsync("/api/test/llm")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await adminKey.GetAsync("/api/test/admin")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await adminKey.GetAsync("/api/test/llm")).StatusCode);
    }

    [Fact]
    public async Task ConsoleUsersPassEveryScopeButAdminNeedsTheAdminRole()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        await factory.CreateAccountAsync(admin, "alice");
        using var alice = await factory.LoginAsync("alice");

        foreach (var scope in Scopes.All.Where(s => s is not (Scopes.Admin or Scopes.Osint)))
        {
            Assert.Equal(HttpStatusCode.OK, (await alice.GetAsync($"/api/test/{scope}")).StatusCode);
        }

        Assert.Equal(HttpStatusCode.Forbidden, (await alice.GetAsync("/api/test/admin")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await alice.GetAsync("/api/test/osint")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await admin.GetAsync("/api/test/osint")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await admin.GetAsync("/api/test/admin")).StatusCode);
    }

    [Fact]
    public async Task ANonAdminKeyIsRefusedOnAccounts()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        using var llm = factory.KeyClient(await factory.CreateKeyAsync(admin, "llm", "audio", "mcp"));

        Assert.Equal(HttpStatusCode.Forbidden, (await llm.GetAsync("/api/accounts")).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await llm.PostAsJsonAsync("/api/accounts", new { userName = "eve", password = BrainFactory.Password })).StatusCode);
        Assert.Equal(HttpStatusCode.Forbidden, (await llm.GetAsync("/api/keys")).StatusCode);
    }
}

using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Mvc.Testing;
using Microsoft.AspNetCore.TestHost;
using Microsoft.Data.Sqlite;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Brain.Access;
using ServeurIa.Core.Access;
using ServeurIa.Core.Modules;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Tests.Brain;

/// <summary>A brain with its own temporary data folder, SQLite file and engines folder.</summary>
public sealed class BrainFactory : WebApplicationFactory<Program>
{
    public const string Password = "Passw0rd-test!";

    private readonly string? _hfBaseUrl;
    private readonly string? _enginesDir;
    private readonly Action<IServiceCollection>? _configure;
    private readonly IReadOnlyDictionary<string, string?>? _settings;

    /// <param name="enginesDir">Folder scanned for <c>engine.yaml</c> instead of an empty one of our own.</param>
    /// <param name="configure">Replaces services after the brain has registered its own (e.g. the host probe).</param>
    /// <param name="bundledManifest">A manifest that ships with the brain: the engine is known but not installed.</param>
    /// <param name="settings">Extra configuration values (<c>WebRoot</c>, <c>SdkWheelDir</c>...).</param>
    public BrainFactory(
        string? hfBaseUrl = null,
        string? manifest = null,
        string? enginesDir = null,
        Action<IServiceCollection>? configure = null,
        string? bundledManifest = null,
        IReadOnlyDictionary<string, string?>? settings = null)
    {
        _settings = settings;
        _hfBaseUrl = hfBaseUrl;
        _enginesDir = enginesDir;
        _configure = configure;
        Dir = Directory.CreateTempSubdirectory("sia-test-").FullName;
        if (manifest is not null)
        {
            Directory.CreateDirectory(Path.Combine(EnginesDir, "test-engine"));
            File.WriteAllText(Path.Combine(EnginesDir, "test-engine", "engine.yaml"), manifest);
        }

        if (bundledManifest is not null)
        {
            Directory.CreateDirectory(Path.Combine(ManifestsDir, "test-engine"));
            File.WriteAllText(Path.Combine(ManifestsDir, "test-engine", "engine.yaml"), bundledManifest);
        }
    }

    public string Dir { get; }

    public string DataDir => Path.Combine(Dir, "data");

    public string ModelsDir => Path.Combine(DataDir, "models");

    public string EnginesDir => _enginesDir ?? Path.Combine(Dir, "engines");

    public string ManifestsDir => Path.Combine(Dir, "manifests");

    public HttpClient NewClient() =>
        CreateClient(new WebApplicationFactoryClientOptions { HandleCookies = true, AllowAutoRedirect = false });

    /// <summary>A client with no cookies that authenticates with an API key.</summary>
    public HttpClient KeyClient(string secret, bool bearer = true)
    {
        var client = CreateClient(new WebApplicationFactoryClientOptions { HandleCookies = false, AllowAutoRedirect = false });
        if (bearer)
        {
            client.DefaultRequestHeaders.Authorization = new("Bearer", secret);
        }
        else
        {
            client.DefaultRequestHeaders.Add("x-api-key", secret);
        }

        return client;
    }

    /// <summary>Creates the first admin (wizard) and signs in.</summary>
    public async Task<HttpClient> AdminAsync(string userName = "admin")
    {
        var client = NewClient();
        var setup = await client.PostAsJsonAsync("/api/setup/admin", new { userName, password = Password });
        setup.EnsureSuccessStatusCode();
        return await SignInAsync(client, userName);
    }

    public async Task<HttpClient> LoginAsync(string userName)
    {
        var client = NewClient();
        return await SignInAsync(client, userName);
    }

    public async Task<Guid> CreateAccountAsync(HttpClient admin, string userName, AccountRole role = AccountRole.User)
    {
        var response = await admin.PostAsJsonAsync("/api/accounts", new { userName, password = Password, role = role.ToString() });
        response.EnsureSuccessStatusCode();
        return (await Json(response)).GetProperty("id").GetGuid();
    }

    /// <summary>Creates a key through the API and returns its secret.</summary>
    public async Task<string> CreateKeyAsync(HttpClient console, params string[] scopes)
    {
        var response = await console.PostAsJsonAsync("/api/keys", new { name = "test key", scopes });
        response.EnsureSuccessStatusCode();
        return (await Json(response)).GetProperty("secret").GetString()!;
    }

    public async Task<Guid> AccountIdAsync(string userName)
    {
        await using var scope = Services.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        return (await db.Accounts.SingleAsync(a => a.UserName == userName)).Id;
    }

    public static async Task<JsonElement> Json(HttpResponseMessage response) =>
        JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement.Clone();

    public static async Task<bool> WaitUntil(Func<Task<bool>> condition, int seconds = 20)
    {
        var deadline = DateTime.UtcNow.AddSeconds(seconds);
        while (DateTime.UtcNow < deadline)
        {
            if (await condition())
            {
                return true;
            }

            await Task.Delay(50);
        }

        return false;
    }

    protected override void ConfigureWebHost(IWebHostBuilder builder)
    {
        builder.ConfigureAppConfiguration((_, config) =>
        {
            var values = new Dictionary<string, string?>
            {
                ["DataDir"] = DataDir,
                ["EnginesDir"] = EnginesDir,
                ["SocketDir"] = Path.Combine(Dir, "s"),
                ["ManifestsDir"] = ManifestsDir,
            };
            foreach (var (key, value) in _settings ?? new Dictionary<string, string?>())
            {
                values[key] = value;
            }

            if (_hfBaseUrl is not null)
            {
                values["HfBaseUrl"] = _hfBaseUrl;
            }

            config.AddInMemoryCollection(values);
        });
        builder.ConfigureServices(services => services.AddSingleton<IBrainModule>(new TestRoutesModule()));
        if (_configure is not null)
        {
            builder.ConfigureTestServices(_configure);
        }
    }

    protected override void Dispose(bool disposing)
    {
        base.Dispose(disposing);
        if (!disposing)
        {
            return;
        }

        SqliteConnection.ClearAllPools();
        try
        {
            Directory.Delete(Dir, recursive: true);
        }
        catch (IOException)
        {
            // Best effort: a lingering handle must not fail the test.
        }
    }

    private static async Task<HttpClient> SignInAsync(HttpClient client, string userName)
    {
        var login = await client.PostAsJsonAsync("/api/auth/login", new { userName, password = Password });
        login.EnsureSuccessStatusCode();
        var csrf = await client.GetFromJsonAsync<JsonElement>("/api/auth/csrf");
        client.DefaultRequestHeaders.Remove(AccessExtensions.CsrfHeader);
        client.DefaultRequestHeaders.Add(AccessExtensions.CsrfHeader, csrf.GetProperty("token").GetString());
        return client;
    }
}

/// <summary>One route per scope, so tests can prove which credential reaches which scope.</summary>
public sealed class TestRoutesModule : IBrainModule
{
    public string Id => "test";

    public void AddServices(IServiceCollection services, IConfiguration configuration)
    {
    }

    public void MapEndpoints(Microsoft.AspNetCore.Routing.IEndpointRouteBuilder endpoints)
    {
        foreach (var scope in Scopes.All)
        {
            endpoints.MapGet($"/api/test/{scope}", () => scope).RequireScope(scope);
        }
    }
}

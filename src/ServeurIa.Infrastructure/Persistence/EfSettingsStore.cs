using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Settings;

namespace ServeurIa.Infrastructure.Persistence;

/// <summary>Settings table, values stored as JSON. Singleton: opens a scope per call.</summary>
public sealed class EfSettingsStore(IServiceScopeFactory scopes) : ISettingsStore
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);

    public async Task<T?> GetAsync<T>(string key, CancellationToken ct)
    {
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var row = await db.Settings.AsNoTracking().FirstOrDefaultAsync(s => s.Key == key, ct);
        return row is null ? default : JsonSerializer.Deserialize<T>(row.JsonValue, Json);
    }

    public async Task SetAsync<T>(string key, T value, CancellationToken ct)
    {
        var json = JsonSerializer.Serialize(value, Json);
        await using var scope = scopes.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var row = await db.Settings.FirstOrDefaultAsync(s => s.Key == key, ct);
        if (row is null)
        {
            db.Settings.Add(new Setting { Key = key, JsonValue = json });
        }
        else
        {
            row.JsonValue = json;
        }

        await db.SaveChangesAsync(ct);
    }
}

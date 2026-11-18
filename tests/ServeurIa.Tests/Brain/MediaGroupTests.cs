using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using ServeurIa.Core.Media;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Tests.Brain;

public class MediaGroupTests
{
    [Fact]
    public async Task GroupMembershipIsOwnedOrderedAndRevisionChecked()
    {
        using var factory = new BrainFactory();
        using var admin = await factory.AdminAsync();
        await factory.CreateAccountAsync(admin, "alice");
        using var alice = await factory.LoginAsync("alice");
        await using var scope = factory.Services.CreateAsyncScope();
        var db = scope.ServiceProvider.GetRequiredService<BrainDbContext>();
        var account = await factory.AccountIdAsync("alice");
        var a = new MediaAsset { AccountId = account, Sha256 = "a" };
        var b = new MediaAsset { AccountId = account, Sha256 = "b" };
        db.AddRange(a, b);
        await db.SaveChangesAsync();
        var url = "/api/media/groups/" + Guid.NewGuid();
        var body = new { revision = 0, name = "Plans", mediaIds = new[] { b.Id, a.Id } };
        Assert.Equal(HttpStatusCode.NotFound, (await admin.PutAsJsonAsync(url, body)).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await alice.PutAsJsonAsync(url, body)).StatusCode);
        Assert.Equal(HttpStatusCode.Conflict, (await alice.PutAsJsonAsync(url, body)).StatusCode);
        Assert.Equal(0, (await admin.GetFromJsonAsync<JsonElement>("/api/media/groups")).GetArrayLength());
        var groups = await alice.GetFromJsonAsync<JsonElement>("/api/media/groups");
        Assert.Equal(b.Id, groups[0].GetProperty("mediaIds")[0].GetGuid());
        Assert.Equal(HttpStatusCode.NoContent, (await alice.DeleteAsync(url + "?revision=1")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await alice.GetAsync("/api/media/" + a.Id + "/info")).StatusCode);
    }
}

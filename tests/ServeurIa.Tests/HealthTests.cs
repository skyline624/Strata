using System.Net;
using ServeurIa.Tests.Brain;

namespace ServeurIa.Tests;

public class HealthTests
{
    [Fact]
    public async Task HealthReturnsOk()
    {
        // The brain gets its own temporary data folder: a bare factory would write ./data next to the test binaries.
        using var factory = new BrainFactory();
        using var client = factory.CreateClient();

        var response = await client.GetAsync("/health");

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
    }
}

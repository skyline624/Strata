using System.Diagnostics;
using System.IO.Compression;
using System.Net;
using System.Text;
using Microsoft.AspNetCore.Http;
using ServeurIa.Core.Web;
using ServeurIa.Infrastructure.Web;

namespace ServeurIa.Tests.Search;

/// <summary>
/// The SSRF rules of the page fetcher, against a real server on loopback. Production policy (the default) must refuse that server;
/// <see cref="FakeWeb.Open"/> is the injected test policy that lets loopback IPv4 through and nothing else.
/// </summary>
public sealed class SafeFetcherTests : IAsyncLifetime
{
    private FakeWeb _web = null!;

    public async Task InitializeAsync() => _web = await FakeWeb.StartAsync();

    public async Task DisposeAsync() => await _web.DisposeAsync();

    private SafeFetcher Fetcher(SafeFetcherOptions? options = null, IpPolicy? policy = null, IHostResolver? resolver = null, TimeProvider? time = null) =>
        new(options ?? FakeWeb.Options(), policy ?? FakeWeb.Open, resolver, time);

    private static Task<WebFetchException> Refused(Task<FetchedPage> fetch) => Assert.ThrowsAsync<WebFetchException>(() => fetch);

    private sealed class MapResolver(Func<string, int, IPAddress[]> answer) : IHostResolver
    {
        private readonly Dictionary<string, int> _calls = [];

        public int Calls(string host) => _calls.GetValueOrDefault(host);

        public Task<IPAddress[]> ResolveAsync(string host, CancellationToken ct)
        {
            _calls[host] = _calls.GetValueOrDefault(host) + 1;
            return Task.FromResult(answer(host, _calls[host]));
        }
    }

    // ---- the production policy

    [Fact]
    public async Task TheProductionPolicyRefusesLoopbackEvenWhenTheNameLooksPublic()
    {
        _web.Html("/", "<p>secret</p>");
        using var fetcher = new SafeFetcher(FakeWeb.Options());

        var byIp = await Refused(fetcher.FetchAsync(new Uri(_web.Base)));
        var byName = await Refused(fetcher.FetchAsync(new Uri($"http://localhost:{_web.Port}/")));

        Assert.Equal(WebFetchFailure.BlockedAddress, byIp.Reason);
        Assert.Equal(WebFetchFailure.BlockedAddress, byName.Reason);
        Assert.Empty(_web.Requests);
    }

    [Theory]
    [InlineData("http://10.0.0.1/")]
    [InlineData("http://192.168.1.33/")]
    [InlineData("http://169.254.169.254/latest/meta-data/")]
    [InlineData("http://100.64.0.1/")]
    [InlineData("http://[::1]/")]
    [InlineData("http://[::ffff:127.0.0.1]/")]
    [InlineData("http://[::ffff:7f00:1]/")]
    [InlineData("http://[fd00:ec2::254]/")]
    [InlineData("http://[fe80::1]/")]
    [InlineData("http://2130706433/")]
    [InlineData("http://0x7f.1/")]
    [InlineData("http://0/")]
    public async Task NonPublicLiteralsAreRefusedBeforeAnyConnection(string url)
    {
        using var fetcher = new SafeFetcher(FakeWeb.Options());

        var e = await Refused(fetcher.FetchAsync(new Uri(url)));

        Assert.Equal(WebFetchFailure.BlockedAddress, e.Reason);
    }

    [Theory]
    [InlineData("ftp://example.com/file", WebFetchFailure.BlockedScheme)]
    [InlineData("file:///etc/passwd", WebFetchFailure.BlockedScheme)]
    [InlineData("gopher://example.com/", WebFetchFailure.BlockedScheme)]
    [InlineData("http://user:pass@example.com/", WebFetchFailure.Credentials)]
    [InlineData("https://token@example.com/", WebFetchFailure.Credentials)]
    [InlineData("http://example.com:22/", WebFetchFailure.BlockedPort)]
    [InlineData("http://example.com:6379/", WebFetchFailure.BlockedPort)]
    [InlineData("https://example.com:8443/", WebFetchFailure.BlockedPort)]
    public async Task SchemesCredentialsAndPortsAreChecked(string url, WebFetchFailure expected)
    {
        // The default options: ports 80 and 443 only.
        using var fetcher = new SafeFetcher(new SafeFetcherOptions());

        var e = await Refused(fetcher.FetchAsync(new Uri(url)));

        Assert.Equal(expected, e.Reason);
    }

    [Fact]
    public async Task ANamePointingToAPrivateAddressIsRefusedWhenTheConnectionIsOpened()
    {
        var resolver = new MapResolver((_, _) => [IPAddress.Parse("10.1.2.3")]);
        using var fetcher = new SafeFetcher(FakeWeb.Options(), IpPolicy.Public, resolver);

        var e = await Refused(fetcher.FetchAsync(new Uri("http://innocent.example/")));

        Assert.Equal(WebFetchFailure.BlockedAddress, e.Reason);
        Assert.Equal(1, resolver.Calls("innocent.example"));
    }

    [Fact]
    public async Task ANameThatAnswersDifferentlyTheSecondTimeIsJudgedAgainOnEveryNewConnection()
    {
        // DNS rebinding: first answer is allowed, the next is a private address. The check is on the address the socket will use,
        // made each time a connection is opened, so the second fetch cannot reach it.
        _web.Route("/", async c =>
        {
            c.Response.ContentType = "text/plain";
            c.Response.Headers.Connection = "close";
            await c.Response.WriteAsync("ok");
        });
        var resolver = new MapResolver((_, call) => [call == 1 ? IPAddress.Loopback : IPAddress.Parse("10.0.0.5")]);
        using var fetcher = new SafeFetcher(FakeWeb.Options(), FakeWeb.Open, resolver);
        var url = new Uri($"http://rebind.example:{_web.Port}/");

        var first = await fetcher.FetchAsync(url);
        var second = await Refused(fetcher.FetchAsync(url));

        Assert.Equal("ok", Encoding.UTF8.GetString(first.Body));
        Assert.Equal(WebFetchFailure.BlockedAddress, second.Reason);
        Assert.Equal(1, _web.Hits("/"));
    }

    [Fact]
    public async Task OnlyTheAllowedAddressesOfAMultiAnswerAreUsed()
    {
        _web.Html("/", "<p>fine</p>");
        var resolver = new MapResolver((_, _) => [IPAddress.Parse("10.9.9.9"), IPAddress.Loopback]);
        using var fetcher = new SafeFetcher(FakeWeb.Options(), FakeWeb.Open, resolver);

        var page = await fetcher.FetchAsync(new Uri($"http://mixed.example:{_web.Port}/"));

        Assert.Contains("fine", Encoding.UTF8.GetString(page.Body), StringComparison.Ordinal);
    }

    // ---- redirects

    [Fact]
    public async Task AFetchFollowsRedirectsAndReportsTheFinalAddress()
    {
        _web.Redirect("/a", "/b", 301).Redirect("/b", "/c", 307).Html("/c", "<p>end</p>");
        using var fetcher = Fetcher();

        var page = await fetcher.FetchAsync(new Uri($"{_web.Base}/a"));

        Assert.Equal($"{_web.Base}/c", page.FinalUri.ToString());
        Assert.Equal(3, _web.Requests.Count);
    }

    [Theory]
    [InlineData("http://10.0.0.1/admin")]
    [InlineData("http://169.254.169.254/latest/meta-data/iam")]
    [InlineData("http://[::ffff:127.0.0.1]/")]
    [InlineData("http://192.168.1.33:80/")]
    public async Task ARedirectToAPrivateAddressIsRefused(string target)
    {
        _web.Redirect("/go", target);
        using var fetcher = Fetcher();

        var e = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/go")));

        Assert.Equal(WebFetchFailure.BlockedAddress, e.Reason);
    }

    [Theory]
    [InlineData("ftp://example.com/x", WebFetchFailure.BlockedScheme)]
    [InlineData("file:///etc/passwd", WebFetchFailure.BlockedScheme)]
    [InlineData("http://user:pw@127.0.0.1/", WebFetchFailure.Credentials)]
    public async Task ARedirectToAnotherSchemeOrToCredentialsIsRefused(string target, WebFetchFailure expected)
    {
        _web.Redirect("/go", target);
        using var fetcher = Fetcher();

        var e = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/go")));

        Assert.Equal(expected, e.Reason);
    }

    [Fact]
    public async Task ARedirectToAPortThatIsNotAllowedIsRefused()
    {
        _web.Redirect("/go", "http://127.0.0.1:22/");
        using var fetcher = Fetcher(new SafeFetcherOptions { AllowedPorts = [_web.Port], HostMinInterval = TimeSpan.Zero });

        var e = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/go")));

        Assert.Equal(WebFetchFailure.BlockedPort, e.Reason);
    }

    [Fact]
    public async Task MoreThanFiveRedirectsFail()
    {
        for (var i = 0; i < 8; i++)
        {
            _web.Redirect($"/r{i}", $"/r{i + 1}");
        }

        _web.Redirect("/loop", "/loop");
        using var fetcher = Fetcher();

        var chain = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/r0")));
        var loop = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/loop")));

        Assert.Equal(WebFetchFailure.TooManyRedirects, chain.Reason);
        Assert.Equal(WebFetchFailure.TooManyRedirects, loop.Reason);
        Assert.Equal(6, _web.Hits("/r0") + _web.Hits("/r1") + _web.Hits("/r2") + _web.Hits("/r3") + _web.Hits("/r4") + _web.Hits("/r5"));
    }

    [Fact]
    public async Task ARedirectWithoutALocationFails()
    {
        _web.Route("/bad", c =>
        {
            c.Response.StatusCode = 302;
            return Task.CompletedTask;
        });
        using var fetcher = Fetcher();

        var e = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/bad")));

        Assert.Equal(WebFetchFailure.HttpStatus, e.Reason);
        Assert.Equal(302, e.HttpStatus);
    }

    // ---- size, type, status, time

    [Fact]
    public async Task ABodyOverTheLimitIsRefusedByItsLengthOrWhileItStreams()
    {
        _web.Route("/declared", c =>
        {
            c.Response.ContentType = "text/plain";
            c.Response.ContentLength = 5000;
            return c.Response.Body.WriteAsync(new byte[5000]).AsTask();
        });
        _web.Route("/endless", async c =>
        {
            c.Response.ContentType = "text/plain";
            var chunk = new byte[16 * 1024];
            try
            {
                while (!c.RequestAborted.IsCancellationRequested)
                {
                    await c.Response.Body.WriteAsync(chunk, c.RequestAborted);
                }
            }
            catch (OperationCanceledException)
            {
                // The fetcher gave up: that is the point.
            }
        });
        using var fetcher = Fetcher();
        var small = new FetchOptions { MaxBytes = 1000 };

        var declared = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/declared"), small));
        var endless = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/endless"), small));

        Assert.Equal(WebFetchFailure.TooLarge, declared.Reason);
        Assert.Equal(WebFetchFailure.TooLarge, endless.Reason);
    }

    [Fact]
    public async Task TheSizeLimitAppliesAfterDecompression()
    {
        // A "zip bomb": 8 MB of zeros in a few KB of gzip.
        using var packed = new MemoryStream();
        await using (var gzip = new GZipStream(packed, CompressionLevel.SmallestSize, leaveOpen: true))
        {
            await gzip.WriteAsync(new byte[8 * 1024 * 1024]);
        }

        var bytes = packed.ToArray();
        _web.Route("/bomb", c =>
        {
            c.Response.ContentType = "text/plain";
            c.Response.Headers.ContentEncoding = "gzip";
            return c.Response.Body.WriteAsync(bytes).AsTask();
        });
        using var fetcher = Fetcher();

        var e = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/bomb"), new FetchOptions { MaxBytes = 1024 * 1024 }));

        Assert.True(bytes.Length < 100 * 1024);
        Assert.Equal(WebFetchFailure.TooLarge, e.Reason);
    }

    [Theory]
    [InlineData("application/zip")]
    [InlineData("application/octet-stream")]
    [InlineData("image/png")]
    [InlineData("video/mp4")]
    public async Task OnlyHtmlTextPdfAndJsonAreRead(string type)
    {
        _web.Text("/file", "data", type);
        using var fetcher = Fetcher();

        var e = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/file")));

        Assert.Equal(WebFetchFailure.ContentType, e.Reason);
    }

    [Theory]
    [InlineData("text/html; charset=utf-8", "text/html")]
    [InlineData("text/plain", "text/plain")]
    [InlineData("text/markdown", "text/markdown")]
    [InlineData("application/json", "application/json")]
    [InlineData("application/pdf", "application/pdf")]
    [InlineData("TEXT/HTML", "text/html")]
    public async Task AllowedTypesAreReturnedWithTheirMediaType(string sent, string expected)
    {
        _web.Text("/file", "data", sent);
        using var fetcher = Fetcher();

        var page = await fetcher.FetchAsync(new Uri($"{_web.Base}/file"));

        Assert.Equal(expected, page.ContentType);
        Assert.Equal("data", Encoding.UTF8.GetString(page.Body));
    }

    [Fact]
    public async Task ACallerCanAskForAnotherSetOfTypes()
    {
        _web.Text("/img", "png", "image/png");
        using var fetcher = Fetcher();

        var page = await fetcher.FetchAsync(new Uri($"{_web.Base}/img"), new FetchOptions { ContentTypes = ["image/*"] });
        var html = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/img"), new FetchOptions { ContentTypes = ["application/pdf"] }));

        Assert.Equal("image/png", page.ContentType);
        Assert.Equal(WebFetchFailure.ContentType, html.Reason);
    }

    [Theory]
    [InlineData(404)]
    [InlineData(403)]
    [InlineData(500)]
    public async Task AnErrorStatusIsReportedWithItsCode(int status)
    {
        _web.Route("/e", c =>
        {
            c.Response.StatusCode = status;
            return Task.CompletedTask;
        });
        using var fetcher = Fetcher();

        var e = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/e")));

        Assert.Equal(WebFetchFailure.HttpStatus, e.Reason);
        Assert.Equal(status, e.HttpStatus);
    }

    [Fact]
    public async Task ASlowServerTimesOutButACallerWhoLeavesIsNotATimeout()
    {
        _web.Route("/slow", async c =>
        {
            c.Response.ContentType = "text/plain";
            await c.Response.WriteAsync("start");
            await c.Response.Body.FlushAsync();
            await Task.Delay(TimeSpan.FromSeconds(30), c.RequestAborted).ContinueWith(_ => { }, TaskScheduler.Default);
        });
        using var fetcher = Fetcher();
        var watch = Stopwatch.StartNew();

        var e = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/slow"), new FetchOptions { Timeout = TimeSpan.FromMilliseconds(500) }));

        Assert.Equal(WebFetchFailure.Timeout, e.Reason);
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(10));
        using var gone = new CancellationTokenSource(TimeSpan.FromMilliseconds(200));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => fetcher.FetchAsync(new Uri($"{_web.Base}/slow"), new FetchOptions { Timeout = TimeSpan.FromSeconds(20) }, gone.Token));
    }

    [Fact]
    public async Task ANameThatDoesNotResolveIsABlockedHostNotACrash()
    {
        var resolver = new MapResolver((_, _) => []);
        using var fetcher = Fetcher(resolver: resolver);

        var e = await Refused(fetcher.FetchAsync(new Uri("http://nowhere.example/")));

        Assert.Equal(WebFetchFailure.BlockedAddress, e.Reason);
    }

    // ---- identity, cookies

    [Fact]
    public async Task TheUserAgentIdentifiesTheBrainAndNoCookieIsKept()
    {
        _web.Route("/c", c =>
        {
            c.Response.Cookies.Append("session", "abc");
            c.Response.ContentType = "text/plain";
            return c.Response.WriteAsync("x");
        });
        using var fetcher = Fetcher();

        await fetcher.FetchAsync(new Uri($"{_web.Base}/c"));
        await fetcher.FetchAsync(new Uri($"{_web.Base}/c"));

        var seen = _web.Seen.ToList();
        Assert.Equal(2, seen.Count);
        Assert.All(seen, r => Assert.StartsWith("ServeurIA-Research/", r["user-agent"], StringComparison.Ordinal));
        Assert.All(seen, r => Assert.False(r.ContainsKey("cookie")));
    }

    // ---- robots.txt

    [Fact]
    public async Task RobotsTxtIsRespectedWhenAskedAndCachedPerHost()
    {
        _web.Text("/robots.txt", "User-agent: *\nDisallow: /private\nAllow: /private/open\n")
            .Html("/public", "<p>a</p>").Html("/private", "<p>b</p>").Html("/private/open", "<p>c</p>");
        using var fetcher = Fetcher();
        var polite = new FetchOptions { RespectRobots = true };

        await fetcher.FetchAsync(new Uri($"{_web.Base}/public"), polite);
        var denied = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/private"), polite));
        await fetcher.FetchAsync(new Uri($"{_web.Base}/private/open"), polite);
        var ignored = await fetcher.FetchAsync(new Uri($"{_web.Base}/private"));

        Assert.Equal(WebFetchFailure.RobotsDisallowed, denied.Reason);
        Assert.Equal(1, _web.Hits("/robots.txt"));
        Assert.Equal("<p>b</p>", Encoding.UTF8.GetString(ignored.Body));
    }

    [Fact]
    public async Task TheGroupNamingOurCrawlerBeatsTheWildcardGroup()
    {
        _web.Text("/robots.txt", "User-agent: *\nAllow: /\n\nUser-agent: ServeurIA-Research\nDisallow: /\n").Html("/x", "<p>x</p>");
        using var fetcher = Fetcher();

        var e = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/x"), new FetchOptions { RespectRobots = true }));

        Assert.Equal(WebFetchFailure.RobotsDisallowed, e.Reason);
    }

    [Fact]
    public async Task AMissingRobotsTxtAllowsEverythingAndAnExpiredOneIsFetchedAgain()
    {
        _web.Html("/x", "<p>x</p>");
        var clock = new Microsoft.Extensions.Time.Testing.FakeTimeProvider();
        using var fetcher = Fetcher(time: clock);
        var polite = new FetchOptions { RespectRobots = true };

        await fetcher.FetchAsync(new Uri($"{_web.Base}/x"), polite);
        await fetcher.FetchAsync(new Uri($"{_web.Base}/x"), polite);
        Assert.Equal(1, _web.Hits("/robots.txt"));
        clock.Advance(TimeSpan.FromHours(25));
        await fetcher.FetchAsync(new Uri($"{_web.Base}/x"), polite);

        Assert.Equal(2, _web.Hits("/robots.txt"));
    }

    [Fact]
    public async Task TheRobotsTxtIsFetchedThroughTheSameRules()
    {
        // A page on a public-looking name whose robots.txt would be on a private address never gets to be asked.
        var resolver = new MapResolver((_, _) => [IPAddress.Parse("10.0.0.9")]);
        using var fetcher = new SafeFetcher(FakeWeb.Options(), IpPolicy.Public, resolver);

        var e = await Refused(fetcher.FetchAsync(new Uri("http://site.example/page"), new FetchOptions { RespectRobots = true }));

        Assert.Equal(WebFetchFailure.BlockedAddress, e.Reason);
    }

    // ---- rate limits

    [Fact]
    public async Task APerKeyLimitCountsRequestsPerMinute()
    {
        _web.Html("/x", "<p>x</p>");
        var clock = new Microsoft.Extensions.Time.Testing.FakeTimeProvider();
        using var fetcher = Fetcher(new SafeFetcherOptions { AllowedPorts = null, KeyRequestsPerMinute = 2, HostMinInterval = TimeSpan.Zero }, time: clock);
        var key = new FetchOptions { RateKey = "account-1" };

        await fetcher.FetchAsync(new Uri($"{_web.Base}/x"), key);
        await fetcher.FetchAsync(new Uri($"{_web.Base}/x"), key);
        var limited = await Refused(fetcher.FetchAsync(new Uri($"{_web.Base}/x"), key));
        await fetcher.FetchAsync(new Uri($"{_web.Base}/x"), new FetchOptions { RateKey = "account-2" });
        await fetcher.FetchAsync(new Uri($"{_web.Base}/x"));
        clock.Advance(TimeSpan.FromSeconds(61));
        await fetcher.FetchAsync(new Uri($"{_web.Base}/x"), key);

        Assert.Equal(WebFetchFailure.RateLimited, limited.Reason);
    }

    [Fact]
    public async Task PolitenessSpacesTheStartsOfRequestsToOneHost()
    {
        _web.Html("/p", "<p>x</p>");
        using var fetcher = Fetcher(new SafeFetcherOptions { AllowedPorts = null, HostMinInterval = TimeSpan.FromMilliseconds(250), HostConcurrency = 4 });
        var polite = new FetchOptions { PolitePerHost = true };
        var watch = Stopwatch.StartNew();

        await Task.WhenAll(Enumerable.Range(0, 4).Select(_ => fetcher.FetchAsync(new Uri($"{_web.Base}/p"), polite)));

        // Four starts at 0, 250, 500 and 750 ms.
        Assert.True(watch.Elapsed >= TimeSpan.FromMilliseconds(700), watch.Elapsed.ToString());
    }

    [Fact]
    public async Task PolitenessCapsTheRequestsInFlightToOneHost()
    {
        var running = 0;
        var peak = 0;
        _web.Route("/p", async c =>
        {
            var now = Interlocked.Increment(ref running);
            int seen;
            while ((seen = Volatile.Read(ref peak)) < now && Interlocked.CompareExchange(ref peak, now, seen) != seen)
            {
            }

            await Task.Delay(300);
            Interlocked.Decrement(ref running);
            c.Response.ContentType = "text/plain";
            await c.Response.WriteAsync("x");
        });
        using var fetcher = Fetcher(new SafeFetcherOptions { AllowedPorts = null, HostMinInterval = TimeSpan.Zero, HostConcurrency = 2 });
        var polite = new FetchOptions { PolitePerHost = true };

        await Task.WhenAll(Enumerable.Range(0, 4).Select(_ => fetcher.FetchAsync(new Uri($"{_web.Base}/p"), polite)));

        Assert.Equal(2, peak);
    }

    [Fact]
    public async Task WithoutPolitenessRequestsAreNotSpaced()
    {
        _web.Html("/x", "<p>x</p>");
        using var fetcher = Fetcher(new SafeFetcherOptions { AllowedPorts = null, HostMinInterval = TimeSpan.FromSeconds(5) });
        var watch = Stopwatch.StartNew();

        for (var i = 0; i < 3; i++)
        {
            await fetcher.FetchAsync(new Uri($"{_web.Base}/x"));
        }

        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(4));
    }

    [Fact]
    public async Task TheBrowserProxyUsesTheSameAddressRule()
    {
        using var fetcher = new SafeFetcher(FakeWeb.Options());
        using var strict = new SafeFetcher();

        var blocked = await Assert.ThrowsAsync<WebFetchException>(() => fetcher.ConnectSocketAsync("127.0.0.1", _web.Port, CancellationToken.None));
        var port = await Assert.ThrowsAsync<WebFetchException>(() => strict.ConnectSocketAsync("example.com", 22, CancellationToken.None));

        Assert.Equal(WebFetchFailure.BlockedAddress, blocked.Reason);
        Assert.Equal(WebFetchFailure.BlockedPort, port.Reason);
    }

    [Fact]
    public void TheRobotsRulesFollowTheLongestMatchAndWildcards()
    {
        var rules = RobotsRules.Parse("User-agent: *\nDisallow: /a\nAllow: /a/b\nDisallow: /*.pdf$\nDisallow: /tmp/*/x\n", "ServeurIA-Research");

        Assert.True(rules.IsAllowed("/"));
        Assert.False(rules.IsAllowed("/a"));
        Assert.False(rules.IsAllowed("/a/c"));
        Assert.True(rules.IsAllowed("/a/b"));
        Assert.False(rules.IsAllowed("/files/report.pdf"));
        Assert.True(rules.IsAllowed("/files/report.pdf?x=1"));
        Assert.False(rules.IsAllowed("/tmp/1/x"));
        Assert.True(rules.IsAllowed("/tmp/1/y"));
        Assert.True(RobotsRules.Parse("", "x").IsAllowed("/anything"));
        Assert.True(RobotsRules.Parse("User-agent: *\nDisallow:\n", "x").IsAllowed("/anything"));
    }
}

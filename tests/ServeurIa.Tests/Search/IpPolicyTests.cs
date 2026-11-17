using System.Net;
using ServeurIa.Infrastructure.Web;

namespace ServeurIa.Tests.Search;

/// <summary>Which addresses the brain may connect to for a caller. One case per range that must stay blocked.</summary>
public class IpPolicyTests
{
    [Theory]
    [InlineData("0.0.0.0")]
    [InlineData("0.1.2.3")]
    [InlineData("127.0.0.1")]
    [InlineData("127.255.255.254")]
    [InlineData("10.0.0.1")]
    [InlineData("10.255.255.255")]
    [InlineData("172.16.0.1")]
    [InlineData("172.31.255.255")]
    [InlineData("192.168.0.1")]
    [InlineData("192.168.1.33")]
    [InlineData("169.254.0.1")]
    [InlineData("169.254.169.254")]
    [InlineData("169.254.170.2")]
    [InlineData("100.64.0.1")]
    [InlineData("100.100.100.200")]
    [InlineData("100.127.255.255")]
    [InlineData("192.0.0.192")]
    [InlineData("192.0.2.5")]
    [InlineData("198.18.0.1")]
    [InlineData("198.19.255.255")]
    [InlineData("198.51.100.7")]
    [InlineData("203.0.113.9")]
    [InlineData("224.0.0.1")]
    [InlineData("239.255.255.250")]
    [InlineData("240.0.0.1")]
    [InlineData("255.255.255.255")]
    [InlineData("::")]
    [InlineData("::1")]
    [InlineData("fe80::1")]
    [InlineData("febf::1")]
    [InlineData("fc00::1")]
    [InlineData("fd00:ec2::254")]
    [InlineData("fdff::1")]
    [InlineData("ff02::1")]
    [InlineData("ff05::2")]
    [InlineData("2001:db8::1")]
    [InlineData("2001::1")]
    [InlineData("100::1")]
    public void NonPublicAddressesAreBlocked(string address)
    {
        Assert.False(IpPolicy.Public.IsAllowed(IPAddress.Parse(address)));
    }

    [Theory]
    // IPv4-mapped IPv6: judged by the IPv4 address inside, in every spelling.
    [InlineData("::ffff:127.0.0.1")]
    [InlineData("::ffff:10.1.2.3")]
    [InlineData("::ffff:192.168.0.1")]
    [InlineData("::ffff:169.254.169.254")]
    [InlineData("::ffff:100.64.0.1")]
    [InlineData("::ffff:7f00:1")]
    [InlineData("0:0:0:0:0:ffff:a00:1")]
    // IPv4-compatible, NAT64 and 6to4 forms that hide a private address.
    [InlineData("::127.0.0.1")]
    [InlineData("::a00:1")]
    [InlineData("64:ff9b::7f00:1")]
    [InlineData("64:ff9b::a9fe:a9fe")]
    [InlineData("2002:7f00:1::")]
    [InlineData("2002:c0a8:101::1")]
    public void PrivateAddressesInIpv6FormsAreBlocked(string address)
    {
        Assert.False(IpPolicy.Public.IsAllowed(IPAddress.Parse(address)));
    }

    [Theory]
    [InlineData("1.1.1.1")]
    [InlineData("8.8.8.8")]
    [InlineData("93.184.216.34")]
    [InlineData("172.15.255.255")]
    [InlineData("172.32.0.1")]
    [InlineData("100.63.255.255")]
    [InlineData("100.128.0.1")]
    [InlineData("169.253.0.1")]
    [InlineData("192.167.255.255")]
    [InlineData("198.17.255.255")]
    [InlineData("198.20.0.1")]
    [InlineData("223.255.255.255")]
    [InlineData("2606:4700:4700::1111")]
    [InlineData("2a00:1450:4007:80d::200e")]
    [InlineData("::ffff:8.8.8.8")]
    [InlineData("64:ff9b::808:808")]
    [InlineData("2002:808:808::1")]
    public void PublicAddressesPass(string address)
    {
        Assert.True(IpPolicy.Public.IsAllowed(IPAddress.Parse(address)));
    }

    [Fact]
    public void ThePolicyForTestsOnlyAddsWhatItIsGiven()
    {
        var policy = IpPolicy.ForTests(ip => ip.Equals(IPAddress.Loopback));

        Assert.True(policy.IsAllowed(IPAddress.Loopback));
        Assert.True(policy.IsAllowed(IPAddress.Parse("8.8.8.8")));
        Assert.False(policy.IsAllowed(IPAddress.Parse("10.0.0.1")));
        Assert.False(policy.IsAllowed(IPAddress.Parse("::ffff:127.0.0.2")));
        // The production policy is not touched by a test policy.
        Assert.False(IpPolicy.Public.IsAllowed(IPAddress.Loopback));
    }
}

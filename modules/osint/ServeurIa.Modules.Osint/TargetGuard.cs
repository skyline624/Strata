using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text.RegularExpressions;
using ServeurIa.Modules.Osint.Domain;

namespace ServeurIa.Modules.Osint;

/// <summary>
/// Checks and normalises a target. Refuses what is not a public target (private, reserved, loopback and link-local addresses, internal
/// names), so SpiderFoot is never pointed at the host's own network. <see cref="SpiderFootTarget"/> is the string SpiderFoot recognises.
/// </summary>
public static partial class TargetGuard
{
    public const int MaxPurposeLength = 500;

    public const int MinPurposeLength = 10;

    // Internal or special-use top-level names (RFC 6761, RFC 6762, RFC 8375 and the usual private suffixes).
    private static readonly HashSet<string> InternalSuffixes = new(StringComparer.Ordinal)
    {
        "localhost", "local", "localdomain", "internal", "intranet", "lan", "home", "corp", "private", "test", "invalid", "example", "onion", "arpa",
    };

    private static readonly (UInt128 Start, UInt128 End)[] Blocked4 = [.. new[]
    {
        "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12", "192.0.0.0/24", "192.0.2.0/24",
        "192.88.99.0/24", "192.168.0.0/16", "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4",
    }.Select(c => Range(c, AddressFamily.InterNetwork))];

    private static readonly (UInt128 Start, UInt128 End)[] Blocked6 = [.. new[]
    {
        "::/128", "::1/128", "64:ff9b::/96", "100::/64", "2001::/23", "2001:db8::/32", "2002::/16", "fc00::/7", "fe80::/10", "fec0::/10", "ff00::/8",
    }.Select(c => Range(c, AddressFamily.InterNetworkV6))];

    /// <summary>E-mail address, username, person name and phone number: natural persons, with their own guardrails.</summary>
    public static bool IsPerson(OsintTargetKind kind) => kind is OsintTargetKind.Email or OsintTargetKind.Username or OsintTargetKind.PersonName or OsintTargetKind.Phone;

    /// <summary>The target as stored.</summary>
    /// <exception cref="OsintException">400 when it is malformed, internal or not public.</exception>
    public static string Normalize(OsintTargetKind kind, string? raw, OsintMode mode)
    {
        var value = (raw ?? "").Trim();
        if (value.Length == 0 || value.Length > 255 || value.Any(char.IsControl))
        {
            throw Bad("The target is required (at most 255 characters).");
        }

        switch (kind)
        {
            case OsintTargetKind.Domain:
                return Domain(value);
            case OsintTargetKind.Ip:
                return Ip(value).ToString();
            case OsintTargetKind.Netblock:
                return Netblock(value, mode);
            case OsintTargetKind.Asn:
                return Asn(value);
            case OsintTargetKind.Email:
                var at = value.LastIndexOf('@');
                return at < 1 || !EmailLocal().IsMatch(value[..at]) ? throw Bad("The e-mail address is not valid.") : value[..at].ToLowerInvariant() + "@" + Domain(value[(at + 1)..]);
            case OsintTargetKind.Username:
                return Username().IsMatch(value) ? value : throw Bad("A username has 2 to 64 letters, digits, dots, dashes or underscores.");
            case OsintTargetKind.PersonName:
                var name = string.Join(' ', value.Split(' ', StringSplitOptions.RemoveEmptyEntries));
                return PersonName().IsMatch(name) && name.Contains(' ', StringComparison.Ordinal) ? name : throw Bad("A person name has at least two words of letters (3 to 100 characters).");
            case OsintTargetKind.Phone:
                return Phone().IsMatch(value) ? value : throw Bad("A phone number is in international format: + then 6 to 15 digits.");
            default:
                throw Bad("Unknown target kind.");
        }
    }

    /// <summary>The string SpiderFoot reads: a person name or a username is quoted.</summary>
    public static string SpiderFootTarget(OsintTargetKind kind, string normalized) =>
        kind is OsintTargetKind.Username or OsintTargetKind.PersonName ? "\"" + normalized + "\"" : normalized;

    /// <summary>False for an address that is not on the public Internet (private, loopback, link-local, multicast, documentation...).</summary>
    public static bool IsPublic(IPAddress address)
    {
        if (address.IsIPv4MappedToIPv6)
        {
            address = address.MapToIPv4();
        }

        var number = ToNumber(address);
        return !Overlaps(number, number, address.AddressFamily == AddressFamily.InterNetwork);
    }

    private static string Domain(string value)
    {
        var name = value.TrimEnd('.').ToLowerInvariant();
        try
        {
            name = new IdnMapping().GetAscii(name);
        }
        catch (ArgumentException)
        {
            throw Bad("The domain name is not valid.");
        }

        if (name.Length > 253 || !HostName().IsMatch(name) || IPAddress.TryParse(name, out _))
        {
            throw Bad("The domain name is not valid.");
        }

        var labels = name.Split('.');
        if (labels.Length < 2)
        {
            throw Bad("An internal name (no dot) is not a valid target.");
        }

        if (InternalSuffixes.Contains(labels[^1]))
        {
            throw Bad("An internal or reserved domain is not a valid target.");
        }

        return TopLevel().IsMatch(labels[^1]) ? name : throw Bad("The domain name is not valid.");
    }

    private static IPAddress Ip(string value)
    {
        if (!IPAddress.TryParse(value, out var ip) || value.Contains('%', StringComparison.Ordinal))
        {
            throw Bad("The IP address is not valid.");
        }

        return IsPublic(ip) ? ip : throw Bad("A private, loopback, link-local or reserved address is not a valid target.");
    }

    private static string Netblock(string value, OsintMode mode)
    {
        var parts = value.Split('/');
        if (parts.Length != 2 || !IPAddress.TryParse(parts[0], out var ip) || !int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out var length))
        {
            throw Bad("A network block is written address/length, e.g. 203.0.114.0/24.");
        }

        var v4 = ip.AddressFamily == AddressFamily.InterNetwork;
        var smallest = v4 ? (mode == OsintMode.Active ? 24 : 20) : 48;
        if (length > (v4 ? 32 : 128) || length < smallest)
        {
            throw Bad($"The block is too large or its length is not valid: at least /{smallest} for this mode.");
        }

        var (start, end) = Range(value, ip.AddressFamily);
        return Overlaps(start, end, v4) ? throw Bad("A block that contains a private, loopback, link-local or reserved address is not a valid target.") : ip + "/" + length;
    }

    private static string Asn(string value)
    {
        var digits = value.StartsWith("AS", StringComparison.OrdinalIgnoreCase) ? value[2..] : value;
        if (!uint.TryParse(digits, NumberStyles.None, CultureInfo.InvariantCulture, out var asn) || asn == 0)
        {
            throw Bad("An AS number is written 64496 or AS64496.");
        }

        // Documentation, private (RFC 6996) and reserved ranges.
        return asn is (>= 64496 and <= 65551) or >= 4_200_000_000u or 23456 ? throw Bad("A private or reserved AS number is not a valid target.") : asn.ToString(CultureInfo.InvariantCulture);
    }

    private static OsintException Bad(string message) => new(400, message);

    private static bool Overlaps(UInt128 start, UInt128 end, bool v4) =>
        (v4 ? Blocked4 : Blocked6).Any(b => start <= b.End && end >= b.Start);

    private static UInt128 ToNumber(IPAddress ip)
    {
        UInt128 value = 0;
        foreach (var b in ip.GetAddressBytes())
        {
            value = (value << 8) | b;
        }

        return value;
    }

    private static (UInt128 Start, UInt128 End) Range(string cidr, AddressFamily family)
    {
        var parts = cidr.Split('/');
        var bits = family == AddressFamily.InterNetwork ? 32 : 128;
        var length = int.Parse(parts[1], CultureInfo.InvariantCulture);
        var host = length >= bits ? UInt128.Zero : (UInt128.One << (bits - length)) - 1;
        var start = ToNumber(IPAddress.Parse(parts[0])) & ~host;
        return (start, start | host);
    }

    [GeneratedRegex(@"^[a-z0-9_]([a-z0-9_-]{0,61}[a-z0-9_])?(\.[a-z0-9_]([a-z0-9_-]{0,61}[a-z0-9_])?)*$")]
    private static partial Regex HostName();

    [GeneratedRegex(@"^([a-z]{2,63}|xn--[a-z0-9-]{1,59})$")]
    private static partial Regex TopLevel();

    [GeneratedRegex(@"^[A-Za-z0-9._%+\-]{1,64}$")]
    private static partial Regex EmailLocal();

    [GeneratedRegex(@"^[\p{L}\p{N}._\-]{2,64}$")]
    private static partial Regex Username();

    [GeneratedRegex(@"^[\p{L}][\p{L}\p{M}'.\- ]{1,98}[\p{L}.]$")]
    private static partial Regex PersonName();

    [GeneratedRegex(@"^\+[1-9][0-9]{5,14}$")]
    private static partial Regex Phone();
}

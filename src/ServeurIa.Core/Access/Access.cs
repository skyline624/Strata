using System.Security.Cryptography;
using System.Text;

namespace ServeurIa.Core.Access;

public enum AccountRole
{
    Admin,
    User,
}

/// <summary>Scopes an API key can carry. <c>admin</c> additionally needs an admin account.</summary>
public static class Scopes
{
    public const string Llm = "llm";
    public const string Audio = "audio";
    public const string Video = "video";
    public const string Image = "image";
    public const string Music = "music";
    public const string Model3d = "3d";
    public const string Search = "search";
    public const string Osint = "osint";
    public const string Mcp = "mcp";
    public const string Admin = "admin";

    /// <summary>Name of the authorization policy for a scope (modules, which cannot see the Brain, use it with <c>RequireAuthorization</c>).</summary>
    public static string Policy(string scope) => PolicyPrefix + scope;

    /// <summary>Policy names are <see cref="PolicyPrefix"/> + scope, so attributes (which need constants) can name them.</summary>
    public const string PolicyPrefix = "scope:";

    public static readonly IReadOnlyList<string> All = [Llm, Audio, Video, Image, Music, Model3d, Search, Osint, Mcp, Admin];
}

/// <summary>The account behind the current request (console cookie or API key); null when anonymous.</summary>
public interface ICurrentAccount
{
    Guid? AccountId { get; }

    AccountRole? Role { get; }
}

/// <summary>Personal data: a global EF filter hides rows whose AccountId is not the current account.</summary>
public interface IAccountOwned
{
    Guid AccountId { get; }
}

/// <summary>Key format <c>sia_</c> + 32 base62 characters; only the SHA-256 is stored.</summary>
public static class ApiKeySecret
{
    private const string Base62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

    public const int PrefixLength = 8;

    public static string Generate() => "sia_" + RandomNumberGenerator.GetString(Base62, 32);

    public static string Prefix(string secret) => secret[..Math.Min(PrefixLength, secret.Length)];

    public static string Hash(string secret) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(secret)));

    public static bool Matches(string secret, string storedHash) =>
        CryptographicOperations.FixedTimeEquals(Encoding.ASCII.GetBytes(Hash(secret)), Encoding.ASCII.GetBytes(storedHash));
}

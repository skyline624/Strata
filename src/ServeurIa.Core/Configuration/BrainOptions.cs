using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Options;

namespace ServeurIa.Core.Configuration;

/// <summary>Brain settings, read from the root configuration (env vars use the <c>SERVEURIA_</c> prefix).</summary>
public sealed class BrainOptions
{
    /// <summary>Holds the SQLite file; relative paths resolve against the working directory.</summary>
    public string DataDir { get; set; } = "./data";

    /// <summary>Downloaded models. Default <c>{DataDir}/models</c>.</summary>
    public string? ModelsDir { get; set; }

    /// <summary>Where <c>engine.yaml</c> files are discovered, recursively. Default <c>{repo}/modules</c>.</summary>
    public string? EnginesDir { get; set; }

    /// <summary>Unix sockets of running engines. Default <c>/tmp/serveur-ia</c> (Linux) or <c>%TEMP%/sia</c>.</summary>
    public string? SocketDir { get; set; }

    /// <summary>Base URL of the model hub; overridden in tests.</summary>
    public string HfBaseUrl { get; set; } = "https://huggingface.co";

    /// <summary>Optional hub token; defaults to the <c>HF_TOKEN</c> environment variable.</summary>
    public string? HfToken { get; set; }
}

public static class BrainOptionsExtensions
{
    /// <summary>Idempotent: binds, fills defaults, validates at startup.</summary>
    public static IServiceCollection AddBrainOptions(this IServiceCollection services)
    {
        services.AddOptions<BrainOptions>().ValidateOnStart();
        services.TryAddEnumerable(ServiceDescriptor.Singleton<IConfigureOptions<BrainOptions>, BrainOptionsSetup>());
        services.TryAddEnumerable(ServiceDescriptor.Singleton<IPostConfigureOptions<BrainOptions>, BrainOptionsSetup>());
        services.TryAddEnumerable(ServiceDescriptor.Singleton<IValidateOptions<BrainOptions>, BrainOptionsSetup>());
        return services;
    }
}

internal sealed class BrainOptionsSetup(IConfiguration configuration)
    : IConfigureOptions<BrainOptions>, IPostConfigureOptions<BrainOptions>, IValidateOptions<BrainOptions>
{
    public void Configure(BrainOptions options) => configuration.Bind(options);

    public void PostConfigure(string? name, BrainOptions options)
    {
        options.DataDir = Path.GetFullPath(options.DataDir);
        options.ModelsDir = Path.GetFullPath(options.ModelsDir ?? Path.Combine(options.DataDir, "models"));
        options.EnginesDir = Path.GetFullPath(options.EnginesDir ?? FindDefaultEnginesDir());
        options.SocketDir = Path.GetFullPath(options.SocketDir ?? DefaultSocketDir());
        options.HfBaseUrl = options.HfBaseUrl.TrimEnd('/');
        options.HfToken ??= Environment.GetEnvironmentVariable("HF_TOKEN");
    }

    public ValidateOptionsResult Validate(string? name, BrainOptions options)
    {
        var errors = new List<string>();
        if (string.IsNullOrWhiteSpace(options.DataDir))
        {
            errors.Add("DataDir must not be empty");
        }

        if (!Uri.TryCreate(options.HfBaseUrl, UriKind.Absolute, out var hf) || hf.Scheme is not ("http" or "https"))
        {
            errors.Add("HfBaseUrl must be an absolute http(s) URL");
        }

        // Unix socket paths are limited to ~104 bytes.
        if (options.SocketDir is { Length: > 60 })
        {
            errors.Add("SocketDir is too long for Unix socket paths (max 60 characters)");
        }

        return errors.Count > 0 ? ValidateOptionsResult.Fail(errors) : ValidateOptionsResult.Success;
    }

    private static string DefaultSocketDir() =>
        OperatingSystem.IsWindows() ? Path.Combine(Path.GetTempPath(), "sia") : "/tmp/serveur-ia";

    /// <summary>In a source checkout, the repo's <c>modules</c> folder sits next to <c>ServeurIa.slnx</c>.</summary>
    private static string FindDefaultEnginesDir()
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "ServeurIa.slnx")))
            {
                return Path.Combine(dir.FullName, "modules");
            }
        }

        return Path.Combine(AppContext.BaseDirectory, "modules");
    }
}

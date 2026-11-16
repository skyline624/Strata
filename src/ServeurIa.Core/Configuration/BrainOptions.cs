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

    /// <summary>
    /// Where <c>engine.yaml</c> files are discovered, recursively: the source tree in a checkout (default
    /// <c>{repo}/modules</c>), or the installed engines, one folder per <c>{id}/{version}</c>, in the image.
    /// </summary>
    public string? EnginesDir { get; set; }

    /// <summary>
    /// Manifests shipped with the brain, <c>{id}/engine.yaml</c>, for engines that are not installed yet.
    /// Default <c>{app}/manifests</c> when that folder exists.
    /// </summary>
    public string? ManifestsDir { get; set; }

    /// <summary>Where engine artifacts are downloaded from when an install names no artifact (the GitHub release assets).</summary>
    public string ReleaseUrl { get; set; } = "https://github.com/skyline624/serveur-ia/releases/latest/download";

    /// <summary>Optional token sent with release downloads (private repository); defaults to <c>GITHUB_TOKEN</c>.</summary>
    public string? ReleaseToken { get; set; }

    /// <summary>Folder holding the engine SDK wheel that Python engines install into their virtual environment.</summary>
    public string? SdkWheelDir { get; set; }

    /// <summary>Python used to create engine virtual environments.</summary>
    public string PythonExe { get; set; } = "python3.12";

    /// <summary>The compiled console, served with a single-page-app fallback. Default <c>{app}/wwwroot</c> when it exists.</summary>
    public string? WebRoot { get; set; }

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
        options.ManifestsDir = Path.GetFullPath(options.ManifestsDir ?? Path.Combine(AppContext.BaseDirectory, "manifests"));
        options.SdkWheelDir = Path.GetFullPath(options.SdkWheelDir ?? Path.Combine(AppContext.BaseDirectory, "sdk"));
        options.WebRoot = Path.GetFullPath(options.WebRoot ?? Path.Combine(AppContext.BaseDirectory, "wwwroot"));
        options.ReleaseUrl = options.ReleaseUrl.TrimEnd('/');
        options.ReleaseToken ??= Environment.GetEnvironmentVariable("GITHUB_TOKEN");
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

        if (!Uri.TryCreate(options.ReleaseUrl, UriKind.Absolute, out var release) || release.Scheme is not ("http" or "https"))
        {
            errors.Add("ReleaseUrl must be an absolute http(s) URL");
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

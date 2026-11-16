namespace ServeurIa.Core.Engines;

/// <summary>The valid engine manifests found under <c>EnginesDir</c>.</summary>
public interface IEngineCatalog
{
    IReadOnlyList<EngineManifest> All { get; }

    EngineManifest? Find(string id);
}

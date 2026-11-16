namespace ServeurIa.Core.Engines;

public interface IEngineCatalog
{
    IReadOnlyList<EngineManifest> All { get; }

    EngineManifest? Find(string id);
}

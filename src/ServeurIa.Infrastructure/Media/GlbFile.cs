using System.Text.Json;
using ServeurIa.Core.Media;

namespace ServeurIa.Infrastructure.Media;

internal static class GlbFile
{
    internal static void Validate(string path)
    {
        using var file = File.OpenRead(path);
        using var reader = new BinaryReader(file);
        try
        {
            if (reader.ReadUInt32() != 0x46546c67 || reader.ReadUInt32() != 2 || reader.ReadUInt32() != file.Length)
                throw Invalid();
            var length = reader.ReadUInt32();
            if (length is 0 or > 16 * 1024 * 1024 || reader.ReadUInt32() != 0x4e4f534a) throw Invalid();
            using var doc = JsonDocument.Parse(reader.ReadBytes((int)length));
            var root = doc.RootElement;
            if (!root.TryGetProperty("asset", out var asset) || asset.GetProperty("version").GetString() != "2.0"
                || !root.TryGetProperty("meshes", out var meshes) || meshes.GetArrayLength() == 0 || HasUri(root)) throw Invalid();
            var binary = reader.ReadUInt32();
            if (reader.ReadUInt32() != 0x004e4942 || binary == 0 || file.Length - file.Position != binary) throw Invalid();
        }
        catch (Exception ex) when (ex is EndOfStreamException or JsonException or InvalidOperationException or KeyNotFoundException)
        {
            throw Invalid();
        }
    }

    private static bool HasUri(JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Array => value.EnumerateArray().Any(HasUri),
        JsonValueKind.Object => value.EnumerateObject().Any(p => p.NameEquals("uri") || HasUri(p.Value)),
        _ => false,
    };

    private static MediaException Invalid() => new(415, "Utilisez un GLB 2.0 avec maillage et ressources incorporées.");
}

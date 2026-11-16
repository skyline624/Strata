namespace ServeurIa.Engine.Sdk;

/// <summary>Launch arguments given by the Brain: <c>--socket</c> (required), <c>--engine-id</c>, <c>--profile</c>.</summary>
public sealed record EngineLaunch(string Socket, string EngineId, string? Profile)
{
    /// <exception cref="ArgumentException">When <c>--socket</c> is missing.</exception>
    public static EngineLaunch Parse(string[] args, string defaultEngineId)
    {
        string? socket = null, engineId = null, profile = null;
        for (var i = 0; i < args.Length; i++)
        {
            var parts = args[i].Split('=', 2);
            var inline = parts.Length == 2 ? parts[1] : null;
            var value = inline ?? (i + 1 < args.Length ? args[i + 1] : null);
            switch (parts[0])
            {
                case "--socket": socket = value; break;
                case "--engine-id": engineId = value; break;
                case "--profile": profile = value; break;
                default: continue; // engine-specific args are not ours
            }

            if (inline is null)
            {
                i++;
            }
        }

        return string.IsNullOrWhiteSpace(socket)
            ? throw new ArgumentException("--socket <path> is required")
            : new EngineLaunch(socket, engineId ?? defaultEngineId, profile);
    }
}

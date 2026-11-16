namespace ServeurIa.Core.Tasks;

/// <summary>State of a record that follows a task (a video sequence, a montage, an image generation).</summary>
public enum JobState
{
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

/// <summary>
/// How a generation engine's stages show on the task: the stage keys the web reads (<c>encode</c>, <c>denoise n/N</c>,
/// <c>decode</c>, <c>mux</c>) and the share of the 0..100 bar each one covers.
/// </summary>
public static class GenerationStages
{
    private static readonly Dictionary<string, (double From, double To)> Ranges = new(StringComparer.OrdinalIgnoreCase)
    {
        ["encode"] = (3, 8),
        ["denoise"] = (8, 88),
        ["decode"] = (88, 96),
        ["mux"] = (96, 99),
    };

    /// <summary>The engine's (done, total) of a stage, as a place on the whole bar and the stage text of the task.</summary>
    public static (long Done, string Stage) Map(double done, double total, string stage)
    {
        var fraction = total > 0 ? Math.Clamp(done / total, 0, 1) : 0;
        var (from, to) = Ranges.GetValueOrDefault(stage, (3, 96));
        var text = stage.Equals("denoise", StringComparison.OrdinalIgnoreCase) && total > 0
            ? $"denoise {(long)Math.Clamp(done, 0, total)}/{(long)total}"
            : stage;
        return ((long)(from + fraction * (to - from)), text);
    }
}

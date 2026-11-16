using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Access;
using ServeurIa.Core.Media;
using ServeurIa.Infrastructure.Persistence;

namespace ServeurIa.Infrastructure.Media;

public static class QueryExtensions
{
    /// <summary>The rows of one account, seen from background code (no current account there) as well as from a request.</summary>
    public static IQueryable<T> OwnedBy<T>(this IQueryable<T> rows, Guid accountId)
        where T : class, IAccountOwned =>
        rows.IgnoreQueryFilters().Where(r => r.AccountId == accountId);
}

/// <summary>The LoRAs a generation asks for, checked and turned into file paths. Shared by the Video and Image modules.</summary>
public static class LoraLookup
{
    public const int MaxPerGeneration = 8;

    public const float MaxWeight = 4;

    /// <exception cref="MediaException">400 too many or bad weight, 404 unknown LoRA, 409 its file is gone.</exception>
    public static async Task<IReadOnlyList<(string Path, float Weight)>> ResolveAsync(
        BrainDbContext db, Guid accountId, IReadOnlyCollection<(Guid Id, float Weight)> wanted, CancellationToken ct)
    {
        if (wanted.Count > MaxPerGeneration)
        {
            throw new MediaException(400, $"At most {MaxPerGeneration} LoRAs per generation.");
        }

        var paths = new List<(string, float)>();
        foreach (var (id, weight) in wanted)
        {
            if (!float.IsFinite(weight) || Math.Abs(weight) > MaxWeight)
            {
                throw new MediaException(400, $"A LoRA weight must be between -{MaxWeight} and {MaxWeight}.");
            }

            var found = await db.Set<Lora>().OwnedBy(accountId).FirstOrDefaultAsync(l => l.Id == id, ct)
                ?? throw new MediaException(404, $"LoRA {id} not found.");
            paths.Add(File.Exists(found.Path) ? (found.Path, weight) : throw new MediaException(409, $"The file of LoRA '{found.Name}' is gone."));
        }

        return paths;
    }
}

using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Domain;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Image.Domain;

namespace ServeurIa.Modules.Image;

/// <summary>Adds the Image entities to the brain database.</summary>
public sealed class ImageModelContributor : IModelContributor
{
    public void Configure(ModelBuilder modelBuilder) =>
        modelBuilder.Entity<Generation>(e =>
        {
            e.ToTable("image_Generations");
            e.HasOne<Account>().WithMany().HasForeignKey(g => g.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(g => new { g.AccountId, g.CreatedAt });
            e.Property(g => g.State).HasConversion<string>();
        });
}

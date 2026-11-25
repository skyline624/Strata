using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Domain;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Search.Domain;

namespace ServeurIa.Modules.Search;

/// <summary>Adds the Search entities to the brain database.</summary>
public sealed class SearchModelContributor : IModelContributor
{
    public void Configure(ModelBuilder modelBuilder) =>
        modelBuilder.Entity<Research>(e =>
        {
            e.ToTable("search_Researches");
            e.HasOne<Account>().WithMany().HasForeignKey(r => r.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(r => new { r.AccountId, r.CreatedAt });
            e.HasOne<Research>().WithMany().HasForeignKey(r => r.SessionRootId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(r => new { r.AccountId, r.SessionRootId, r.CreatedAt });
            e.Property(r => r.State).HasConversion<string>();
        });
}

using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Video.Domain;

namespace ServeurIa.Modules.Video;

/// <summary>Adds the Video entities to the brain database.</summary>
public sealed class VideoModelContributor : IModelContributor
{
    public void Configure(ModelBuilder modelBuilder)
    {
        modelBuilder.Entity<Sequence>(e =>
        {
            e.ToTable("video_Sequences");
            e.HasOne<Account>().WithMany().HasForeignKey(s => s.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasOne<MediaAsset>().WithMany().HasForeignKey(s => s.MediaId).OnDelete(DeleteBehavior.SetNull);
            e.HasOne<Sequence>().WithMany().HasForeignKey(s => s.ParentSequenceId).OnDelete(DeleteBehavior.SetNull);
            e.HasIndex(s => new { s.AccountId, s.CreatedAt });
            e.Property(s => s.Mode).HasConversion<string>();
            e.Property(s => s.State).HasConversion<string>();
        });

        modelBuilder.Entity<Lora>(e =>
        {
            e.ToTable("video_Loras");
            e.HasOne<Account>().WithMany().HasForeignKey(l => l.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.Property(l => l.Name).UseCollation("NOCASE");
            e.HasIndex(l => new { l.AccountId, l.Name }).IsUnique();
        });

        modelBuilder.Entity<Montage>(e =>
        {
            e.ToTable("video_Montages");
            e.HasOne<Account>().WithMany().HasForeignKey(m => m.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasOne<MediaAsset>().WithMany().HasForeignKey(m => m.MediaId).OnDelete(DeleteBehavior.SetNull);
            e.HasOne<MediaAsset>().WithMany().HasForeignKey(m => m.MusicMediaId).OnDelete(DeleteBehavior.SetNull);
            e.HasIndex(m => new { m.AccountId, m.CreatedAt });
            e.Property(m => m.State).HasConversion<string>();
        });
    }
}

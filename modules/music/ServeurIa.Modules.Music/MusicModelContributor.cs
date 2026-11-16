using Microsoft.EntityFrameworkCore;
using ServeurIa.Core.Domain;
using ServeurIa.Core.Media;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Music.Domain;

namespace ServeurIa.Modules.Music;

/// <summary>Adds the Music entities to the brain database.</summary>
public sealed class MusicModelContributor : IModelContributor
{
    public void Configure(ModelBuilder modelBuilder)
    {
        modelBuilder.Entity<Playlist>(e =>
        {
            e.ToTable("music_Playlists");
            e.HasOne<Account>().WithMany().HasForeignKey(p => p.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasOne<MediaAsset>().WithMany().HasForeignKey(p => p.AssemblyMediaId).OnDelete(DeleteBehavior.SetNull);
            e.HasOne<MediaAsset>().WithMany().HasForeignKey(p => p.BackgroundMediaId).OnDelete(DeleteBehavior.SetNull);
            e.HasOne<MediaAsset>().WithMany().HasForeignKey(p => p.ThumbnailMediaId).OnDelete(DeleteBehavior.SetNull);
            e.HasOne<MediaAsset>().WithMany().HasForeignKey(p => p.VideoMediaId).OnDelete(DeleteBehavior.SetNull);
            e.HasIndex(p => new { p.AccountId, p.UpdatedAt });
            e.Property(p => p.AssemblyState).HasConversion<string>();
            e.Property(p => p.VideoState).HasConversion<string>();
            e.Property(p => p.DraftState).HasConversion<string>();
            e.Ignore(p => p.VideoTitleProposals);
        });

        modelBuilder.Entity<PlaylistTrack>(e =>
        {
            e.ToTable("music_PlaylistTracks");
            e.HasOne<Account>().WithMany().HasForeignKey(t => t.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasOne<Playlist>().WithMany().HasForeignKey(t => t.PlaylistId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(t => new { t.PlaylistId, t.Position });
            e.Ignore(t => t.Takes);
            e.Ignore(t => t.TitleProposals);
        });

        modelBuilder.Entity<Song>(e =>
        {
            e.ToTable("music_Songs");
            e.HasOne<Account>().WithMany().HasForeignKey(s => s.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(s => new { s.AccountId, s.CreatedAt });
            e.Property(s => s.State).HasConversion<string>();
        });
    }
}

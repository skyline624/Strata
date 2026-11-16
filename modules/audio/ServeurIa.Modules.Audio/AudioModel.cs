using System.Text.Json;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.ChangeTracking;
using ServeurIa.Core.Domain;
using ServeurIa.Infrastructure.Persistence;
using ServeurIa.Modules.Audio.Domain;

namespace ServeurIa.Modules.Audio;

/// <summary>Adds the Audio entities to the brain database.</summary>
public sealed class AudioModel : IModelContributor
{
    public void Configure(ModelBuilder modelBuilder)
    {
        modelBuilder.Entity<Person>(e =>
        {
            e.ToTable("AudioPersons");
            e.HasOne<Account>().WithMany().HasForeignKey(p => p.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.Property(p => p.Name).UseCollation("NOCASE");
            e.HasIndex(p => new { p.AccountId, p.Name }).IsUnique();
            e.Property(p => p.Aliases)
                .HasConversion(
                    v => JsonSerializer.Serialize(v, (JsonSerializerOptions?)null),
                    v => JsonSerializer.Deserialize<string[]>(v, (JsonSerializerOptions?)null) ?? Array.Empty<string>(),
                    new ValueComparer<string[]>(
                        (a, b) => a!.SequenceEqual(b!),
                        v => v.Aggregate(0, (h, s) => HashCode.Combine(h, s)),
                        v => v.ToArray()));
        });

        modelBuilder.Entity<VoicePrint>(e =>
        {
            e.ToTable("AudioVoicePrints");
            e.HasOne<Person>().WithMany().HasForeignKey(p => p.PersonId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(p => new { p.AccountId, p.PersonId });
            e.Property(p => p.Vector)
                .HasConversion(
                    v => ToBytes(v),
                    v => ToFloats(v),
                    new ValueComparer<float[]>(
                        (a, b) => a!.SequenceEqual(b!),
                        v => v.Aggregate(0, (h, f) => HashCode.Combine(h, f)),
                        v => v.ToArray()));
        });

        modelBuilder.Entity<Transcription>(e =>
        {
            e.ToTable("AudioTranscriptions");
            e.HasOne<Account>().WithMany().HasForeignKey(t => t.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(t => new { t.AccountId, t.CreatedAt });
            e.Property(t => t.Status).HasConversion<string>();
        });

        modelBuilder.Entity<SummaryRecord>(e =>
        {
            e.ToTable("AudioSummaries");
            e.HasOne<Transcription>().WithMany().HasForeignKey(s => s.TranscriptionId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(s => new { s.AccountId, s.TranscriptionId });
        });

        modelBuilder.Entity<ReferenceVoice>(e =>
        {
            e.ToTable("AudioReferenceVoices");
            e.HasOne<Account>().WithMany().HasForeignKey(v => v.AccountId).OnDelete(DeleteBehavior.Cascade);
            e.HasIndex(v => v.AccountId);
        });
    }

    private static byte[] ToBytes(float[] v)
    {
        var bytes = new byte[v.Length * sizeof(float)];
        Buffer.BlockCopy(v, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    private static float[] ToFloats(byte[] b)
    {
        var v = new float[b.Length / sizeof(float)];
        Buffer.BlockCopy(b, 0, v, 0, v.Length * sizeof(float));
        return v;
    }
}

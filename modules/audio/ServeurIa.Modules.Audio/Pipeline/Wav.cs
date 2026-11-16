using System.Buffers.Binary;

namespace ServeurIa.Modules.Audio.Pipeline;

public static class Wav
{
    /// <summary>A 44-byte header for mono 16-bit PCM.</summary>
    public static byte[] Header(int pcmBytes, int sampleRate)
    {
        var h = new byte[44];
        "RIFF"u8.CopyTo(h);
        BinaryPrimitives.WriteInt32LittleEndian(h.AsSpan(4), 36 + pcmBytes);
        "WAVEfmt "u8.CopyTo(h.AsSpan(8));
        BinaryPrimitives.WriteInt32LittleEndian(h.AsSpan(16), 16);
        BinaryPrimitives.WriteInt16LittleEndian(h.AsSpan(20), 1);
        BinaryPrimitives.WriteInt16LittleEndian(h.AsSpan(22), 1);
        BinaryPrimitives.WriteInt32LittleEndian(h.AsSpan(24), sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(h.AsSpan(28), sampleRate * 2);
        BinaryPrimitives.WriteInt16LittleEndian(h.AsSpan(32), 2);
        BinaryPrimitives.WriteInt16LittleEndian(h.AsSpan(34), 16);
        "data"u8.CopyTo(h.AsSpan(36));
        BinaryPrimitives.WriteInt32LittleEndian(h.AsSpan(40), pcmBytes);
        return h;
    }

    /// <summary>Duration from the RIFF header; null when the file is not a readable WAV.</summary>
    public static double? Duration(string path)
    {
        try
        {
            using var file = File.OpenRead(path);
            Span<byte> head = stackalloc byte[12];
            if (file.Read(head) < 12 || !head[..4].SequenceEqual("RIFF"u8) || !head[8..12].SequenceEqual("WAVE"u8))
            {
                return null;
            }

            var byteRate = 0;
            Span<byte> chunk = stackalloc byte[8];
            Span<byte> fmt = stackalloc byte[16];
            while (file.Read(chunk) == 8)
            {
                var size = BinaryPrimitives.ReadUInt32LittleEndian(chunk[4..]);
                if (chunk[..4].SequenceEqual("fmt "u8))
                {
                    if (file.Read(fmt) < 16)
                    {
                        return null;
                    }

                    byteRate = BinaryPrimitives.ReadInt32LittleEndian(fmt[8..]);
                    file.Seek(size - 16 + (size & 1), SeekOrigin.Current);
                }
                else if (chunk[..4].SequenceEqual("data"u8))
                {
                    return byteRate > 0 ? Math.Min(size, file.Length - file.Position) / (double)byteRate : null;
                }
                else
                {
                    file.Seek(size + (size & 1), SeekOrigin.Current);
                }
            }
        }
        catch (IOException)
        {
            return null;
        }

        return null;
    }
}

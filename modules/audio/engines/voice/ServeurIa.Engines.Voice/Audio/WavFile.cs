using System.Buffers.Binary;
using System.Text;

namespace ServeurIa.Engines.Voice.Audio;

/// <summary>Minimal RIFF/WAVE reader (PCM 16-bit, float32) and writer (PCM 16-bit mono).</summary>
public static class WavFile
{
    /// <summary>Decodes a WAV buffer to mono float samples at its native rate.</summary>
    public static (float[] Samples, int SampleRate) ReadMono(ReadOnlySpan<byte> wav)
    {
        if (wav.Length < 12 || !wav[..4].SequenceEqual("RIFF"u8) || !wav.Slice(8, 4).SequenceEqual("WAVE"u8))
        {
            throw new InvalidDataException("not a RIFF/WAVE buffer");
        }

        int channels = 0, sampleRate = 0, bits = 0, format = 0, dataOffset = -1, dataLength = 0;
        var position = 12;
        while (position + 8 <= wav.Length)
        {
            var id = Encoding.ASCII.GetString(wav.Slice(position, 4));
            var size = BinaryPrimitives.ReadInt32LittleEndian(wav[(position + 4)..]);
            var body = position + 8;
            if (id == "fmt " && body + 16 <= wav.Length)
            {
                format = BinaryPrimitives.ReadInt16LittleEndian(wav[body..]);
                channels = BinaryPrimitives.ReadInt16LittleEndian(wav[(body + 2)..]);
                sampleRate = BinaryPrimitives.ReadInt32LittleEndian(wav[(body + 4)..]);
                bits = BinaryPrimitives.ReadInt16LittleEndian(wav[(body + 14)..]);
            }
            else if (id == "data")
            {
                dataOffset = body;
                dataLength = Math.Min(size < 0 ? int.MaxValue : size, wav.Length - body); // tolerate truncated / streaming headers
                break;
            }

            position = body + size + (size & 1);
        }

        if (dataOffset < 0 || channels <= 0 || sampleRate <= 0)
        {
            throw new InvalidDataException("WAV has no usable fmt/data chunk");
        }

        var data = wav.Slice(dataOffset, dataLength);
        var interleaved = (format, bits) switch
        {
            (1, 16) or (0xFFFE, 16) => Pcm.FromS16le(data),
            (3, 32) => Pcm.FromF32le(data[..(data.Length / 4 * 4)]),
            _ => throw new NotSupportedException($"WAV format {format} with {bits} bits is not supported (use PCM16 or float32)"),
        };
        return (Pcm.Downmix(interleaved[..(interleaved.Length / channels * channels)], channels), sampleRate);
    }

    /// <summary>Encodes mono samples as a 16-bit PCM WAV file.</summary>
    public static byte[] WriteMono(ReadOnlySpan<float> samples, int sampleRate)
    {
        var data = Pcm.ToS16le(samples);
        var wav = new byte[44 + data.Length];
        var header = wav.AsSpan();
        "RIFF"u8.CopyTo(header);
        BinaryPrimitives.WriteInt32LittleEndian(header[4..], 36 + data.Length);
        "WAVEfmt "u8.CopyTo(header[8..]);
        BinaryPrimitives.WriteInt32LittleEndian(header[16..], 16);
        BinaryPrimitives.WriteInt16LittleEndian(header[20..], 1);
        BinaryPrimitives.WriteInt16LittleEndian(header[22..], 1);
        BinaryPrimitives.WriteInt32LittleEndian(header[24..], sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(header[28..], sampleRate * 2);
        BinaryPrimitives.WriteInt16LittleEndian(header[32..], 2);
        BinaryPrimitives.WriteInt16LittleEndian(header[34..], 16);
        "data"u8.CopyTo(header[36..]);
        BinaryPrimitives.WriteInt32LittleEndian(header[40..], data.Length);
        data.CopyTo(wav, 44);
        return wav;
    }
}

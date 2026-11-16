using System.Buffers.Binary;

namespace ServeurIa.Engines.Voice.Audio;

/// <summary>Sample format conversions. Audio inside the engine is mono float32 in [-1, 1].</summary>
public static class Pcm
{
    public static float[] FromF32le(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length % sizeof(float) != 0)
        {
            throw new InvalidDataException($"pcm_f32le length {bytes.Length} is not a multiple of 4");
        }

        var samples = new float[bytes.Length / sizeof(float)];
        for (var i = 0; i < samples.Length; i++)
        {
            samples[i] = BinaryPrimitives.ReadSingleLittleEndian(bytes[(i * 4)..]);
        }

        return samples;
    }

    /// <summary>Averages interleaved channels into one.</summary>
    public static float[] Downmix(float[] interleaved, int channels)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);
        if (channels == 1)
        {
            return interleaved;
        }

        var mono = new float[interleaved.Length / channels];
        for (var i = 0; i < mono.Length; i++)
        {
            var sum = 0f;
            for (var c = 0; c < channels; c++)
            {
                sum += interleaved[(i * channels) + c];
            }

            mono[i] = sum / channels;
        }

        return mono;
    }

    /// <summary>Linear-interpolation resampling. Good enough for speech models; ffmpeg does the proper job for files.</summary>
    public static float[] Resample(float[] mono, int fromRate, int toRate)
    {
        if (fromRate <= 0 || toRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(fromRate), "sample rates must be positive");
        }

        if (fromRate == toRate || mono.Length == 0)
        {
            return mono;
        }

        var length = (int)((long)mono.Length * toRate / fromRate);
        var output = new float[length];
        var step = (double)fromRate / toRate;
        for (var i = 0; i < length; i++)
        {
            var position = i * step;
            var index = (int)position;
            var fraction = (float)(position - index);
            var next = Math.Min(index + 1, mono.Length - 1);
            output[i] = (mono[index] * (1 - fraction)) + (mono[next] * fraction);
        }

        return output;
    }

    /// <summary>Clamps to [-1, 1] and encodes as signed 16-bit little-endian.</summary>
    public static byte[] ToS16le(ReadOnlySpan<float> samples)
    {
        var bytes = new byte[samples.Length * 2];
        for (var i = 0; i < samples.Length; i++)
        {
            BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(i * 2), (short)(Math.Clamp(samples[i], -1f, 1f) * 32767f));
        }

        return bytes;
    }

    public static float[] FromS16le(ReadOnlySpan<byte> bytes)
    {
        var samples = new float[bytes.Length / 2];
        for (var i = 0; i < samples.Length; i++)
        {
            samples[i] = BinaryPrimitives.ReadInt16LittleEndian(bytes[(i * 2)..]) / 32768f;
        }

        return samples;
    }
}

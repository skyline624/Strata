using System.Buffers.Binary;
using ServeurIa.Engines.Voice.Asr;
using ServeurIa.Engines.Voice.Audio;

namespace ServeurIa.Engines.Voice.Tests;

public class AudioTests
{
    [Fact]
    public void F32leRoundTripsAndRejectsPartialSamples()
    {
        var bytes = new byte[8];
        BinaryPrimitives.WriteSingleLittleEndian(bytes, 0.5f);
        BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(4), -0.25f);

        Assert.Equal([0.5f, -0.25f], Pcm.FromF32le(bytes));
        Assert.Throws<InvalidDataException>(() => Pcm.FromF32le(new byte[7]));
    }

    [Fact]
    public void DownmixAveragesChannels()
    {
        Assert.Equal([0.5f, 0.25f], Pcm.Downmix([1f, 0f, 0.5f, 0f], 2));
        Assert.Throws<ArgumentOutOfRangeException>(() => Pcm.Downmix([1f], 0));
    }

    [Fact]
    public void ResampleKeepsDurationAndInterpolates()
    {
        var down = Pcm.Resample(new float[48000], 48000, 16000);
        Assert.Equal(16000, down.Length);

        var up = Pcm.Resample([0f, 1f], 1, 2);
        Assert.Equal([0f, 0.5f, 1f, 1f], up);
        Assert.Same(down, Pcm.Resample(down, 16000, 16000));
    }

    [Fact]
    public void S16leClampsAndRoundTrips()
    {
        var bytes = Pcm.ToS16le([1.5f, -1.5f, 0f, 0.5f]);

        Assert.Equal(8, bytes.Length);
        Assert.Equal(32767, BinaryPrimitives.ReadInt16LittleEndian(bytes));
        Assert.Equal(-32767, BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(2)));
        var back = Pcm.FromS16le(bytes);
        Assert.Equal(0.5f, back[3], 1e-3f);
    }

    [Fact]
    public void WavRoundTripsMonoAndMixesStereo()
    {
        float[] samples = [0f, 0.25f, -0.25f, 0.5f];
        var (decoded, rate) = WavFile.ReadMono(WavFile.WriteMono(samples, 24000));

        Assert.Equal(24000, rate);
        Assert.Equal(samples.Length, decoded.Length);
        for (var i = 0; i < samples.Length; i++)
        {
            Assert.Equal(samples[i], decoded[i], 1e-3f);
        }

        // Re-label a mono WAV as stereo: two interleaved samples now make one frame.
        var wav = WavFile.WriteMono(samples, 16000);
        BinaryPrimitives.WriteInt16LittleEndian(wav.AsSpan(22), 2);
        var (stereo, _) = WavFile.ReadMono(wav);
        Assert.Equal(2, stereo.Length);
        Assert.Equal(0.125f, stereo[0], 1e-3f);
    }

    [Fact]
    public void WavRejectsGarbage() => Assert.Throws<InvalidDataException>(() => WavFile.ReadMono(new byte[64]));

    [Fact]
    public void ChunkerKeepsShortAudioWhole()
    {
        var chunks = AudioChunker.Split(new float[16000 * 10], 16000);

        Assert.Equal([(0, 160000)], chunks);
    }

    [Fact]
    public void ChunkerCutsInTheQuietestFrameAndCoversEverything()
    {
        const int rate = 16000;
        var samples = new float[rate * 70];
        Array.Fill(samples, 0.5f);
        var silence = rate * 27; // inside the last 5 s of the first 30 s window
        Array.Clear(samples, silence, rate / 10);

        var chunks = AudioChunker.Split(samples, rate);

        Assert.Equal(3, chunks.Count);
        Assert.InRange(chunks[0].End, silence, silence + (rate / 10));
        Assert.Equal(0, chunks[0].Start);
        Assert.Equal(chunks[0].End, chunks[1].Start);
        Assert.Equal(chunks[1].End, chunks[2].Start);
        Assert.Equal(samples.Length, chunks[^1].End);
        Assert.All(chunks, c => Assert.True(c.End - c.Start <= rate * 30));
    }
}

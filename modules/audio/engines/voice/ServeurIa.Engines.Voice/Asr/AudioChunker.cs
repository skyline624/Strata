namespace ServeurIa.Engines.Voice.Asr;

/// <summary>
/// Cuts long audio into windows the encoder handles well. Each cut lands on the quietest 100 ms frame
/// inside the last seconds of a window, so words are rarely split.
/// </summary>
public static class AudioChunker
{
    private const int FramesPerSecond = 10; // frames per second (100 ms)

    public static List<(int Start, int End)> Split(float[] samples, int sampleRate, double maxSeconds = 30, double searchSeconds = 5)
    {
        var chunks = new List<(int, int)>();
        var max = (int)(maxSeconds * sampleRate);
        var frame = sampleRate / FramesPerSecond;
        var start = 0;
        while (samples.Length - start > max)
        {
            var windowStart = start + max - (int)(searchSeconds * sampleRate);
            var cut = start + max;
            var quietest = double.MaxValue;
            for (var f = windowStart; f + frame <= start + max; f += frame)
            {
                double energy = 0;
                for (var i = f; i < f + frame; i++)
                {
                    energy += samples[i] * samples[i];
                }

                if (energy < quietest)
                {
                    quietest = energy;
                    cut = f + (frame / 2);
                }
            }

            chunks.Add((start, cut));
            start = cut;
        }

        if (samples.Length - start > 0)
        {
            chunks.Add((start, samples.Length));
        }

        return chunks;
    }
}

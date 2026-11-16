using System.Text;

namespace ServeurIa.Engines.Voice.Asr;

public readonly record struct TokenEmission(int Token, int Frame, int Duration, float Probability);

public sealed record WordTiming(string Text, double Start, double End, float Confidence);

/// <summary>
/// Token-and-Duration Transducer greedy decoding. At each step the joint predicts a token and a
/// duration (how many encoder frames to advance); the duration logits are concatenated after the
/// vocabulary logits (<c>[vocab 8193 | durations 5]</c> for parakeet v3). The prediction-network state
/// advances only when a non-blank token is emitted.
/// </summary>
public static class TdtDecoder
{
    /// <summary>With duration 0 the loop stays on the same frame to emit more; bound it so a degenerate run cannot spin.</summary>
    private const int MaxSymbolsPerFrame = 10;

    /// <summary>A far larger tail means the output is not laid out as expected: advance one frame at a time.</summary>
    private const int MaxPlausibleDurations = 16;

    /// <summary>Encoder frames are 80 ms apart (10 ms mel hop, 8x subsampling).</summary>
    public const double FrameSeconds = 0.08;

    public static List<TokenEmission> Decode(ParakeetSessions sessions, Vocabulary vocabulary, float[] encoderOutput, long frames, CancellationToken ct)
    {
        var emissions = new List<TokenEmission>();
        var previous = vocabulary.Bos;
        float[] state1 = new float[2 * ParakeetSessions.StateDim], state2 = new float[2 * ParakeetSessions.StateDim];
        var frame = new float[ParakeetSessions.HiddenDim];
        long t = 0, step = 0;
        var symbolsAtFrame = 0;
        var maxSteps = ((frames + 1) * (MaxSymbolsPerFrame + 1)) + 16;

        while (t < frames && step++ < maxSteps)
        {
            ct.ThrowIfCancellationRequested();
            for (var h = 0; h < frame.Length; h++)
            {
                frame[h] = encoderOutput[(h * frames) + t];
            }

            var (logits, newState1, newState2) = sessions.DecodeStep(frame, previous, state1, state2);
            var durations = logits.Length - vocabulary.Size;
            var token = ArgMax(logits, 0, vocabulary.Size);
            var duration = durations is > 0 and <= MaxPlausibleDurations ? ArgMax(logits, vocabulary.Size, durations) : 1;

            var emitted = !vocabulary.IsSpecial(token);
            if (emitted)
            {
                emissions.Add(new TokenEmission(token, (int)t, duration, Probability(logits, vocabulary.Size, token)));
                previous = token;
                (state1, state2) = (newState1, newState2); // a blank must not advance the predictor
                symbolsAtFrame++;
            }

            if (duration > 0)
            {
                t += duration;
                symbolsAtFrame = 0;
            }
            else if (!emitted || symbolsAtFrame >= MaxSymbolsPerFrame)
            {
                t++;
                symbolsAtFrame = 0;
            }
        }

        return emissions;
    }

    /// <summary>Groups emitted tokens into words; a piece starting with the SentencePiece marker begins a new word.</summary>
    public static List<WordTiming> BuildWords(IReadOnlyList<TokenEmission> emissions, Vocabulary vocabulary, double offsetSeconds, double chunkSeconds)
    {
        var words = new List<WordTiming>();
        var text = new StringBuilder();
        double start = 0, lastEnd = 0;
        var probabilities = new List<float>();

        void Flush()
        {
            if (text.Length > 0)
            {
                words.Add(new WordTiming(text.ToString(), offsetSeconds + start, offsetSeconds + lastEnd, probabilities.Average()));
            }

            text.Clear();
            probabilities.Clear();
        }

        foreach (var e in emissions)
        {
            var piece = vocabulary.Piece(e.Token);
            if (piece.StartsWith(Vocabulary.WordMarker) || text.Length == 0)
            {
                // The previous word ends no later than where this one starts.
                var begin = e.Frame * FrameSeconds;
                lastEnd = Math.Min(lastEnd, begin);
                Flush();
                start = begin;
            }

            text.Append(piece.Replace(Vocabulary.WordMarker.ToString(), ""));
            probabilities.Add(e.Probability);
            lastEnd = Math.Min(chunkSeconds, (e.Frame + Math.Max(1, e.Duration)) * FrameSeconds);
        }

        Flush();
        return words;
    }

    private static float Probability(float[] logits, int vocabSize, int token)
    {
        var max = float.NegativeInfinity;
        for (var i = 0; i < vocabSize; i++)
        {
            max = Math.Max(max, logits[i]);
        }

        double sum = 0;
        for (var i = 0; i < vocabSize; i++)
        {
            sum += Math.Exp(logits[i] - max);
        }

        return (float)(Math.Exp(logits[token] - max) / sum);
    }

    private static int ArgMax(float[] values, int offset, int count)
    {
        var best = 0;
        for (var i = 1; i < Math.Min(count, values.Length - offset); i++)
        {
            if (values[offset + i] > values[offset + best])
            {
                best = i;
            }
        }

        return best;
    }
}

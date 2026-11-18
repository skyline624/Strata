using Google.Protobuf;
using ServeurIa.Engines.Voice.Asr;
using ServeurIa.Engines.Voice.Speakers;
using ServeurIa.Engines.Voice.Tts;

namespace ServeurIa.Engines.Voice.Tests;

public class TextAndMappingTests
{
    [Theory]
    [InlineData("", true)]
    [InlineData("  ", true)]
    [InlineData("-1", true)]
    [InlineData("0", false)]
    [InlineData("0,1", false)]
    [InlineData(null, false)]
    public void NoCardIsVisibleWhenTheBrainLeavesTheListEmpty(string? cudaVisibleDevices, bool hidden) =>
        Assert.Equal(hidden, OnnxRuntimeSelector.HidesEveryDevice(cudaVisibleDevices));

    [Fact]
    public void SplitsOnSentenceEndsAndKeepsPunctuation()
    {
        var pieces = TtsText.SplitSentences("Hello there.  How are you? Fine!  Trailing words").ToList();

        Assert.Equal(["Hello there.", "How are you?", "Fine!", "Trailing words"], pieces);
    }

    [Fact]
    public void CutsLongRunsAtCommas()
    {
        var run = string.Join(", ", Enumerable.Repeat("some words here", 30));

        var pieces = TtsText.SplitSentences(run, maxChars: 100).ToList();

        Assert.All(pieces, p => Assert.True(p.Length <= 100, p));
        Assert.True(pieces.Count > 3);
        Assert.Equal(run.Replace(" ", ""), string.Concat(pieces).Replace(" ", ""));
    }

    [Fact]
    public void CleanStripsMarkdownAndEmoji()
    {
        var cleaned = TtsText.Clean("# Title\n\n**Bold** and *italic* with `code` and [a link](http://x.y) \U0001F600\n- first\n- second");

        Assert.Equal("Title. Bold and italic with code and a link. first. second", cleaned);
        Assert.Equal("", TtsText.Clean(""));
    }

    [Fact]
    public void PrepareReturnsNothingForEmptyText() => Assert.Empty(TtsText.Prepare("  \n "));

    [Fact]
    public void FrenchWordTimingJoinsSubwordsAndClampsToTheAudioWindow()
    {
        var words = FrenchTranscriber.BuildWords([" Bon", "jour", ",", " ici", "."], [0, 0.2f, 0.5f, 1, 1.5f], [0.2f, 0.3f, 0.1f, 0.5f, 2], 30, 2);
        Assert.Equal(["Bonjour,", "ici."], words.Select(word => word.Text));
        Assert.Equal(30, words[0].Start);
        Assert.Equal(31, words[1].Start);
        Assert.Equal(32, words[1].End);
    }

    [Fact]
    public void QwenResolvesFrenchAndLegacyVoiceIds()
    {
        Assert.Equal("vivian", Synthesizer.ResolveVoice(""));
        Assert.Equal("vivian", Synthesizer.ResolveVoice("ff_siwis"));
        Assert.Equal("vivian", Synthesizer.ResolveVoice("VIVIAN"));
        Assert.Equal("french", Synthesizer.ResolveLanguage("fr-FR", ""));
        Assert.Equal("french", Synthesizer.ResolveLanguage("", "FF_SIWIS"));
        Assert.Equal("auto", Synthesizer.ResolveLanguage("", "ryan"));
        Assert.Throws<ArgumentException>(() => Synthesizer.ResolveVoice("nobody"));
        Assert.Throws<ArgumentException>(() => Synthesizer.ResolveLanguage("xx", ""));
    }

    [Fact]
    public void VocabularyKeepsTheTokenBeforeTheLastSpace()
    {
        var vocabulary = new Vocabulary(["<unk> 0", "▁a 1", "b 2", "<blk> 3"]);

        Assert.Equal(4, vocabulary.Size);
        Assert.Equal(3, vocabulary.Blank);
        Assert.Equal("▁a", vocabulary.Piece(1));
        Assert.True(vocabulary.IsSpecial(3));
        Assert.False(vocabulary.IsSpecial(1));
        Assert.Throws<InvalidDataException>(() => new Vocabulary([]));
    }

    [Fact]
    public void WordsGroupTokensWithIncreasingTimes()
    {
        var vocabulary = new Vocabulary(["<unk> 0", "▁hel 1", "lo 2", "▁wor 3", "ld. 4", "<blk> 5"]);
        TokenEmission[] emissions =
        [
            new(1, 2, 1, 0.9f), new(2, 3, 1, 0.7f), new(3, 8, 1, 0.5f), new(4, 9, 3, 0.9f),
        ];

        var words = TdtDecoder.BuildWords(emissions, vocabulary, offsetSeconds: 10, chunkSeconds: 0.8);

        Assert.Equal(["hello", "world."], words.Select(w => w.Text));
        Assert.Equal(10 + (2 * TdtDecoder.FrameSeconds), words[0].Start, 6);
        Assert.Equal(10 + (8 * TdtDecoder.FrameSeconds), words[1].Start, 6);
        Assert.True(words[0].End <= words[1].Start);
        Assert.Equal(0.8f, words[0].Confidence, 1e-5f);
        Assert.Equal(10.8, words[1].End, 6); // clipped to the end of the chunk
        Assert.Empty(TdtDecoder.BuildWords([], vocabulary, 0, 1));
    }

    [Fact]
    public void CosineSeparatesSimilarFromOrthogonalVectors()
    {
        Assert.Equal(1f, VoiceEmbedder.Cosine([1f, 2f], [2f, 4f]), 1e-6f);
        Assert.Equal(0f, VoiceEmbedder.Cosine([1f, 0f], [0f, 1f]), 1e-6f);
        Assert.Equal(0f, VoiceEmbedder.Cosine([0f, 0f], [1f, 1f]));
        Assert.Throws<ArgumentException>(() => VoiceEmbedder.Cosine([1f], [1f, 2f]));
    }

    [Fact]
    public void TranscriptMapsSegmentsAndOptionallyWords()
    {
        var transcription = new Transcription(
            "hello world",
            2.5,
            [new TranscribedSegment("hello world", 0.1, 1.9)],
            [new WordTiming("hello", 0.1, 0.5, 0.9f), new WordTiming("world", 0.6, 1.9, 0.8f)]);

        var withWords = transcription.ToProto("en", withWords: true);
        var withoutWords = transcription.ToProto("", withWords: false);

        Assert.Equal("hello world", withWords.Text);
        Assert.Equal("en", withWords.Language);
        Assert.Equal(2.5, withWords.DurationSeconds);
        Assert.Equal(1.9, Assert.Single(withWords.Segments).End);
        Assert.Equal(["hello", "world"], withWords.Words.Select(w => w.Text));
        Assert.Equal(0.8f, withWords.Words[1].Confidence);
        Assert.Empty(withoutWords.Words);
        Assert.Single(withoutWords.Segments);
    }

    [Fact]
    public void DiarizationMapsTurnsAndEmbeddingsWithModelId()
    {
        var result = new DiarizationResult(
            [new SpeakerSpan("SPEAKER_00", 0, 1.5), new SpeakerSpan("SPEAKER_01", 1.5, 3)],
            [new SpeakerVoice("SPEAKER_00", [0.1f, 0.2f], 1.5)]);

        var proto = result.ToProto();

        Assert.Equal(2, proto.Turns.Count);
        Assert.Equal("SPEAKER_01", proto.Turns[1].Speaker);
        var speaker = Assert.Single(proto.Speakers);
        Assert.Equal([0.1f, 0.2f], speaker.Vector);
        Assert.Equal(VoiceEmbedder.ModelId, speaker.ModelId);
        Assert.Equal(1.5, speaker.SpeechSeconds);
    }

    [Fact]
    public void ChunksCarryPcmS16leAndTheFinalFlag()
    {
        var chunk = ProtoMapping.ToChunk([0f, 0.5f], 24000, final: true);

        Assert.Equal(24000u, chunk.SampleRate);
        Assert.True(chunk.Final);
        Assert.Equal(4, chunk.PcmS16Le.Length);
        Assert.Equal(ByteString.CopyFrom(0, 0, 0xFF, 0x3F), chunk.PcmS16Le); // 0.5 * 32767 = 16383 = 0x3FFF
    }

    [Fact]
    public void OptionsReadTheEnvironment()
    {
        var env = new Dictionary<string, string>
        {
            ["SERVEURIA_MODELS_DIR"] = "/models",
            ["VOICE_ONNX_PROVIDER"] = "CPU",
            ["VOICE_NUM_THREADS"] = "3",
            ["VOICE_CLUSTERING_THRESHOLD"] = "0.8",
            ["VOICE_PYTHON_PATH"] = "/opt/qwen/bin/python",
        };

        var options = VoiceOptions.FromEnvironment(k => env.GetValueOrDefault(k));

        Assert.Equal("/models", options.ModelsDir);
        Assert.Equal(OnnxProvider.Cpu, options.Provider);
        Assert.Equal(3, options.NumThreads);
        Assert.Equal(0.8f, options.ClusteringThreshold);
        Assert.Equal("/opt/qwen/bin/python", options.PythonPath);
        Assert.Equal(OnnxProvider.Auto, VoiceOptions.FromEnvironment(_ => null).Provider);
    }

    [Theory]
    [InlineData("VOICE_ONNX_PROVIDER", "gpu")]
    [InlineData("VOICE_ONNX_PROVIDER", "7")]
    [InlineData("VOICE_NUM_THREADS", "0")]
    [InlineData("VOICE_CLUSTERING_THRESHOLD", "-1")]
    public void OptionsRejectBadValues(string key, string value) =>
        Assert.Throws<ArgumentException>(() => VoiceOptions.FromEnvironment(k => k == key ? value : null));
}

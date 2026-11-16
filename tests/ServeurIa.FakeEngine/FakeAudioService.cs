using Grpc.Core;
using ServeurIa.Contracts.Audio.V1;
using AudioGrpc = ServeurIa.Contracts.Audio.V1.Audio;

namespace ServeurIa.FakeEngine;

/// <summary>Deterministic audio engine: fixed transcript, two speakers, silent speech.</summary>
internal sealed class FakeAudioService : AudioGrpc.AudioBase
{
    private const string ModelId = "fake-audio";

    public override async Task Transcribe(TranscribeRequest request, IServerStreamWriter<TranscribeEvent> responseStream, ServerCallContext context)
    {
        await responseStream.WriteAsync(new TranscribeEvent { Progress = new Progress { Done = 1, Total = 2, Stage = "decode" } });
        await responseStream.WriteAsync(new TranscribeEvent { Progress = new Progress { Done = 2, Total = 2, Stage = "transcribe" } });

        var transcript = new Transcript { Text = "hello world", Language = "en", DurationSeconds = 1.0 };
        transcript.Segments.Add(new Segment { Text = "hello world", Start = 0.0, End = 1.0 });
        transcript.Words.Add(new Word { Text = "hello", Start = 0.0, End = 0.5, Confidence = 0.9f });
        transcript.Words.Add(new Word { Text = "world", Start = 0.5, End = 1.0, Confidence = 0.8f });
        await responseStream.WriteAsync(new TranscribeEvent { Result = transcript });
    }

    public override async Task Diarize(DiarizeRequest request, IServerStreamWriter<DiarizeEvent> responseStream, ServerCallContext context)
    {
        await responseStream.WriteAsync(new DiarizeEvent { Progress = new Progress { Done = 1, Total = 1, Stage = "cluster" } });

        var result = new Diarization();
        result.Turns.Add(new SpeakerTurn { Speaker = "SPEAKER_00", Start = 0.0, End = 1.0 });
        result.Turns.Add(new SpeakerTurn { Speaker = "SPEAKER_01", Start = 1.0, End = 2.0 });
        foreach (var (speaker, seed) in new[] { ("SPEAKER_00", 0.1f), ("SPEAKER_01", 0.5f) })
        {
            var embedding = new SpeakerEmbedding { Speaker = speaker, SpeechSeconds = 1.0, ModelId = ModelId };
            embedding.Vector.AddRange([seed, seed + 0.1f, seed + 0.2f, seed + 0.3f]);
            result.Speakers.Add(embedding);
        }

        await responseStream.WriteAsync(new DiarizeEvent { Result = result });
    }

    public override Task<EmbedVoiceReply> EmbedVoice(EmbedVoiceRequest request, ServerCallContext context)
    {
        var reply = new EmbedVoiceReply { ModelId = ModelId, SpeechSeconds = 1.0 };
        reply.Vector.AddRange([0.1f, 0.2f, 0.3f, 0.4f]);
        return Task.FromResult(reply);
    }

    public override async Task Synthesize(SynthesizeRequest request, IServerStreamWriter<AudioChunk> responseStream, ServerCallContext context)
    {
        var sampleRate = request.SampleRate == 0 ? 24000u : request.SampleRate;
        var silence = Google.Protobuf.ByteString.CopyFrom(new byte[sampleRate / 10 * 2]); // 100 ms of s16le
        for (var i = 0; i < 3; i++)
        {
            await responseStream.WriteAsync(new AudioChunk { PcmS16Le = silence, SampleRate = sampleRate, Final = i == 2 });
        }
    }

    public override Task<ListVoicesReply> ListVoices(ListVoicesRequest request, ServerCallContext context)
    {
        var reply = new ListVoicesReply();
        reply.Voices.Add(new Voice { Id = "fake-voice", Language = "en", Model = ModelId, Cloning = false });
        return Task.FromResult(reply);
    }
}

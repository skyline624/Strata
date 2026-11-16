using Google.Protobuf;
using ServeurIa.Contracts.Audio.V1;
using ServeurIa.Engines.Voice.Asr;
using ServeurIa.Engines.Voice.Audio;
using ServeurIa.Engines.Voice.Speakers;
using ServeurIa.Engines.Voice.Tts;
using ProtoVoice = ServeurIa.Contracts.Audio.V1.Voice;

namespace ServeurIa.Engines.Voice;

/// <summary>Maps the engine's own types to the <c>audio.proto</c> messages.</summary>
public static class ProtoMapping
{
    public static Transcript ToProto(this Transcription transcription, string language, bool withWords)
    {
        var transcript = new Transcript { Text = transcription.Text, Language = language, DurationSeconds = transcription.DurationSeconds };
        transcript.Segments.AddRange(transcription.Segments.Select(s => new Segment { Text = s.Text, Start = s.Start, End = s.End }));
        if (withWords)
        {
            transcript.Words.AddRange(transcription.Words.Select(w => new Word { Text = w.Text, Start = w.Start, End = w.End, Confidence = w.Confidence }));
        }

        return transcript;
    }

    public static Diarization ToProto(this DiarizationResult diarization)
    {
        var result = new Diarization();
        result.Turns.AddRange(diarization.Turns.Select(t => new SpeakerTurn { Speaker = t.Speaker, Start = t.Start, End = t.End }));
        foreach (var speaker in diarization.Speakers)
        {
            var embedding = new SpeakerEmbedding { Speaker = speaker.Speaker, SpeechSeconds = speaker.SpeechSeconds, ModelId = VoiceEmbedder.ModelId };
            embedding.Vector.AddRange(speaker.Vector);
            result.Speakers.Add(embedding);
        }

        return result;
    }

    public static AudioChunk ToChunk(float[] samples, int sampleRate, bool final) =>
        new() { PcmS16Le = ByteString.CopyFrom(Pcm.ToS16le(samples)), SampleRate = (uint)sampleRate, Final = final };

    public static ProtoVoice ToProto(this VoiceInfo voice) => new() { Id = voice.Id, Language = voice.Language, Model = voice.Model, Cloning = voice.Cloning };
}

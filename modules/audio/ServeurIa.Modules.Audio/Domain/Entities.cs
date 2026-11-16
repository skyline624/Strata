using ServeurIa.Core.Access;

namespace ServeurIa.Modules.Audio.Domain;

public enum TranscriptionStatus
{
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

/// <summary>A person known by voice. Belongs to one account; nothing here is ever shared across accounts.</summary>
public sealed class Person : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string Name { get; set; } = "";

    public string[] Aliases { get; set; } = [];

    public DateTimeOffset CreatedAt { get; set; }
}

/// <summary>A voice embedding the account explicitly agreed to keep (<see cref="ConsentAt"/>).</summary>
public sealed class VoicePrint : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid PersonId { get; set; }

    public Guid AccountId { get; set; }

    public float[] Vector { get; set; } = [];

    /// <summary>Embedding model; prints of another model are never compared.</summary>
    public string ModelId { get; set; } = "";

    public double SpeechSeconds { get; set; }

    /// <summary>Where it came from, e.g. <c>transcription:&lt;id&gt;:SPEAKER_00</c>.</summary>
    public string Source { get; set; } = "";

    public DateTimeOffset ConsentAt { get; set; }

    public DateTimeOffset CreatedAt { get; set; }
}

public sealed class Transcription : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string Title { get; set; } = "";

    /// <summary>Audio file under <c>{DataDir}/media/&lt;accountId&gt;</c>.</summary>
    public string MediaPath { get; set; } = "";

    public Guid TaskId { get; set; }

    public TranscriptionStatus Status { get; set; }

    public string? Language { get; set; }

    public double? DurationSeconds { get; set; }

    public string? Error { get; set; }

    /// <summary>JSON <c>List&lt;Turn&gt;</c> (with words).</summary>
    public string TurnsJson { get; set; } = "[]";

    /// <summary>JSON <c>List&lt;SpeakerRecord&gt;</c>: diarization embeddings and the person each speaker is bound to.</summary>
    public string SpeakersJson { get; set; } = "[]";

    public DateTimeOffset CreatedAt { get; set; }
}

public sealed class SummaryRecord : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public Guid TranscriptionId { get; set; }

    /// <summary><c>structured</c> or <c>narrative</c>.</summary>
    public string Style { get; set; } = "";

    public string? Model { get; set; }

    public string Language { get; set; } = "en";

    public string Text { get; set; } = "";

    public DateTimeOffset CreatedAt { get; set; }
}

/// <summary>A clip an account uploaded to clone a voice in speech synthesis.</summary>
public sealed class ReferenceVoice : IAccountOwned
{
    public Guid Id { get; set; } = Guid.NewGuid();

    public Guid AccountId { get; set; }

    public string Name { get; set; } = "";

    /// <summary>Exact transcript of the clip.</summary>
    public string Text { get; set; } = "";

    public string Language { get; set; } = "en";

    public string FilePath { get; set; } = "";

    public double DurationSeconds { get; set; }

    public DateTimeOffset ConsentAt { get; set; }

    public DateTimeOffset CreatedAt { get; set; }
}

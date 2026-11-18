from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class AudioInput(_message.Message):
    __slots__ = ("path", "pcm_f32le", "sample_rate", "channels")
    PATH_FIELD_NUMBER: _ClassVar[int]
    PCM_F32LE_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_RATE_FIELD_NUMBER: _ClassVar[int]
    CHANNELS_FIELD_NUMBER: _ClassVar[int]
    path: str
    pcm_f32le: bytes
    sample_rate: int
    channels: int
    def __init__(self, path: _Optional[str] = ..., pcm_f32le: _Optional[bytes] = ..., sample_rate: _Optional[int] = ..., channels: _Optional[int] = ...) -> None: ...

class Progress(_message.Message):
    __slots__ = ("done", "total", "stage")
    DONE_FIELD_NUMBER: _ClassVar[int]
    TOTAL_FIELD_NUMBER: _ClassVar[int]
    STAGE_FIELD_NUMBER: _ClassVar[int]
    done: float
    total: float
    stage: str
    def __init__(self, done: _Optional[float] = ..., total: _Optional[float] = ..., stage: _Optional[str] = ...) -> None: ...

class TranscribeRequest(_message.Message):
    __slots__ = ("audio", "language", "word_timestamps", "split_channels", "channel_diarization")
    AUDIO_FIELD_NUMBER: _ClassVar[int]
    LANGUAGE_FIELD_NUMBER: _ClassVar[int]
    WORD_TIMESTAMPS_FIELD_NUMBER: _ClassVar[int]
    SPLIT_CHANNELS_FIELD_NUMBER: _ClassVar[int]
    CHANNEL_DIARIZATION_FIELD_NUMBER: _ClassVar[int]
    audio: AudioInput
    language: str
    word_timestamps: bool
    split_channels: bool
    channel_diarization: DiarizeRequest
    def __init__(self, audio: _Optional[_Union[AudioInput, _Mapping]] = ..., language: _Optional[str] = ..., word_timestamps: _Optional[bool] = ..., split_channels: _Optional[bool] = ..., channel_diarization: _Optional[_Union[DiarizeRequest, _Mapping]] = ...) -> None: ...

class TranscribeEvent(_message.Message):
    __slots__ = ("progress", "result")
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    progress: Progress
    result: Transcript
    def __init__(self, progress: _Optional[_Union[Progress, _Mapping]] = ..., result: _Optional[_Union[Transcript, _Mapping]] = ...) -> None: ...

class Transcript(_message.Message):
    __slots__ = ("text", "language", "duration_seconds", "segments", "words", "channels_aligned", "channel_speakers")
    TEXT_FIELD_NUMBER: _ClassVar[int]
    LANGUAGE_FIELD_NUMBER: _ClassVar[int]
    DURATION_SECONDS_FIELD_NUMBER: _ClassVar[int]
    SEGMENTS_FIELD_NUMBER: _ClassVar[int]
    WORDS_FIELD_NUMBER: _ClassVar[int]
    CHANNELS_ALIGNED_FIELD_NUMBER: _ClassVar[int]
    CHANNEL_SPEAKERS_FIELD_NUMBER: _ClassVar[int]
    text: str
    language: str
    duration_seconds: float
    segments: _containers.RepeatedCompositeFieldContainer[Segment]
    words: _containers.RepeatedCompositeFieldContainer[Word]
    channels_aligned: bool
    channel_speakers: _containers.RepeatedCompositeFieldContainer[SpeakerEmbedding]
    def __init__(self, text: _Optional[str] = ..., language: _Optional[str] = ..., duration_seconds: _Optional[float] = ..., segments: _Optional[_Iterable[_Union[Segment, _Mapping]]] = ..., words: _Optional[_Iterable[_Union[Word, _Mapping]]] = ..., channels_aligned: _Optional[bool] = ..., channel_speakers: _Optional[_Iterable[_Union[SpeakerEmbedding, _Mapping]]] = ...) -> None: ...

class Segment(_message.Message):
    __slots__ = ("text", "start", "end", "speaker", "words")
    TEXT_FIELD_NUMBER: _ClassVar[int]
    START_FIELD_NUMBER: _ClassVar[int]
    END_FIELD_NUMBER: _ClassVar[int]
    SPEAKER_FIELD_NUMBER: _ClassVar[int]
    WORDS_FIELD_NUMBER: _ClassVar[int]
    text: str
    start: float
    end: float
    speaker: str
    words: _containers.RepeatedCompositeFieldContainer[Word]
    def __init__(self, text: _Optional[str] = ..., start: _Optional[float] = ..., end: _Optional[float] = ..., speaker: _Optional[str] = ..., words: _Optional[_Iterable[_Union[Word, _Mapping]]] = ...) -> None: ...

class Word(_message.Message):
    __slots__ = ("text", "start", "end", "confidence")
    TEXT_FIELD_NUMBER: _ClassVar[int]
    START_FIELD_NUMBER: _ClassVar[int]
    END_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    text: str
    start: float
    end: float
    confidence: float
    def __init__(self, text: _Optional[str] = ..., start: _Optional[float] = ..., end: _Optional[float] = ..., confidence: _Optional[float] = ...) -> None: ...

class DiarizeRequest(_message.Message):
    __slots__ = ("audio", "num_speakers", "clustering_threshold", "min_speakers", "max_speakers")
    AUDIO_FIELD_NUMBER: _ClassVar[int]
    NUM_SPEAKERS_FIELD_NUMBER: _ClassVar[int]
    CLUSTERING_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    MIN_SPEAKERS_FIELD_NUMBER: _ClassVar[int]
    MAX_SPEAKERS_FIELD_NUMBER: _ClassVar[int]
    audio: AudioInput
    num_speakers: int
    clustering_threshold: float
    min_speakers: int
    max_speakers: int
    def __init__(self, audio: _Optional[_Union[AudioInput, _Mapping]] = ..., num_speakers: _Optional[int] = ..., clustering_threshold: _Optional[float] = ..., min_speakers: _Optional[int] = ..., max_speakers: _Optional[int] = ...) -> None: ...

class DiarizeEvent(_message.Message):
    __slots__ = ("progress", "result")
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    progress: Progress
    result: Diarization
    def __init__(self, progress: _Optional[_Union[Progress, _Mapping]] = ..., result: _Optional[_Union[Diarization, _Mapping]] = ...) -> None: ...

class Diarization(_message.Message):
    __slots__ = ("turns", "speakers")
    TURNS_FIELD_NUMBER: _ClassVar[int]
    SPEAKERS_FIELD_NUMBER: _ClassVar[int]
    turns: _containers.RepeatedCompositeFieldContainer[SpeakerTurn]
    speakers: _containers.RepeatedCompositeFieldContainer[SpeakerEmbedding]
    def __init__(self, turns: _Optional[_Iterable[_Union[SpeakerTurn, _Mapping]]] = ..., speakers: _Optional[_Iterable[_Union[SpeakerEmbedding, _Mapping]]] = ...) -> None: ...

class SpeakerTurn(_message.Message):
    __slots__ = ("speaker", "start", "end")
    SPEAKER_FIELD_NUMBER: _ClassVar[int]
    START_FIELD_NUMBER: _ClassVar[int]
    END_FIELD_NUMBER: _ClassVar[int]
    speaker: str
    start: float
    end: float
    def __init__(self, speaker: _Optional[str] = ..., start: _Optional[float] = ..., end: _Optional[float] = ...) -> None: ...

class SpeakerEmbedding(_message.Message):
    __slots__ = ("speaker", "vector", "speech_seconds", "model_id")
    SPEAKER_FIELD_NUMBER: _ClassVar[int]
    VECTOR_FIELD_NUMBER: _ClassVar[int]
    SPEECH_SECONDS_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    speaker: str
    vector: _containers.RepeatedScalarFieldContainer[float]
    speech_seconds: float
    model_id: str
    def __init__(self, speaker: _Optional[str] = ..., vector: _Optional[_Iterable[float]] = ..., speech_seconds: _Optional[float] = ..., model_id: _Optional[str] = ...) -> None: ...

class EmbedVoiceRequest(_message.Message):
    __slots__ = ("audio",)
    AUDIO_FIELD_NUMBER: _ClassVar[int]
    audio: AudioInput
    def __init__(self, audio: _Optional[_Union[AudioInput, _Mapping]] = ...) -> None: ...

class EmbedVoiceReply(_message.Message):
    __slots__ = ("vector", "model_id", "speech_seconds")
    VECTOR_FIELD_NUMBER: _ClassVar[int]
    MODEL_ID_FIELD_NUMBER: _ClassVar[int]
    SPEECH_SECONDS_FIELD_NUMBER: _ClassVar[int]
    vector: _containers.RepeatedScalarFieldContainer[float]
    model_id: str
    speech_seconds: float
    def __init__(self, vector: _Optional[_Iterable[float]] = ..., model_id: _Optional[str] = ..., speech_seconds: _Optional[float] = ...) -> None: ...

class SynthesizeRequest(_message.Message):
    __slots__ = ("text", "voice", "language", "speed", "reference_audio", "reference_text", "sample_rate", "instructions")
    TEXT_FIELD_NUMBER: _ClassVar[int]
    VOICE_FIELD_NUMBER: _ClassVar[int]
    LANGUAGE_FIELD_NUMBER: _ClassVar[int]
    SPEED_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_AUDIO_FIELD_NUMBER: _ClassVar[int]
    REFERENCE_TEXT_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_RATE_FIELD_NUMBER: _ClassVar[int]
    INSTRUCTIONS_FIELD_NUMBER: _ClassVar[int]
    text: str
    voice: str
    language: str
    speed: float
    reference_audio: AudioInput
    reference_text: str
    sample_rate: int
    instructions: str
    def __init__(self, text: _Optional[str] = ..., voice: _Optional[str] = ..., language: _Optional[str] = ..., speed: _Optional[float] = ..., reference_audio: _Optional[_Union[AudioInput, _Mapping]] = ..., reference_text: _Optional[str] = ..., sample_rate: _Optional[int] = ..., instructions: _Optional[str] = ...) -> None: ...

class AudioChunk(_message.Message):
    __slots__ = ("pcm_s16le", "sample_rate", "final")
    PCM_S16LE_FIELD_NUMBER: _ClassVar[int]
    SAMPLE_RATE_FIELD_NUMBER: _ClassVar[int]
    FINAL_FIELD_NUMBER: _ClassVar[int]
    pcm_s16le: bytes
    sample_rate: int
    final: bool
    def __init__(self, pcm_s16le: _Optional[bytes] = ..., sample_rate: _Optional[int] = ..., final: _Optional[bool] = ...) -> None: ...

class ListVoicesRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ListVoicesReply(_message.Message):
    __slots__ = ("voices",)
    VOICES_FIELD_NUMBER: _ClassVar[int]
    voices: _containers.RepeatedCompositeFieldContainer[Voice]
    def __init__(self, voices: _Optional[_Iterable[_Union[Voice, _Mapping]]] = ...) -> None: ...

class Voice(_message.Message):
    __slots__ = ("id", "language", "model", "cloning")
    ID_FIELD_NUMBER: _ClassVar[int]
    LANGUAGE_FIELD_NUMBER: _ClassVar[int]
    MODEL_FIELD_NUMBER: _ClassVar[int]
    CLONING_FIELD_NUMBER: _ClassVar[int]
    id: str
    language: str
    model: str
    cloning: bool
    def __init__(self, id: _Optional[str] = ..., language: _Optional[str] = ..., model: _Optional[str] = ..., cloning: _Optional[bool] = ...) -> None: ...

from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ChainOfThought(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    CHAIN_OF_THOUGHT_UNSPECIFIED: _ClassVar[ChainOfThought]
    CHAIN_OF_THOUGHT_FULL: _ClassVar[ChainOfThought]
    CHAIN_OF_THOUGHT_MELODY: _ClassVar[ChainOfThought]
    CHAIN_OF_THOUGHT_OFF: _ClassVar[ChainOfThought]
CHAIN_OF_THOUGHT_UNSPECIFIED: ChainOfThought
CHAIN_OF_THOUGHT_FULL: ChainOfThought
CHAIN_OF_THOUGHT_MELODY: ChainOfThought
CHAIN_OF_THOUGHT_OFF: ChainOfThought

class SongRequest(_message.Message):
    __slots__ = ("model", "lyrics", "style", "abc_score", "chain_of_thought", "steps", "cfg", "seed", "output_path")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    LYRICS_FIELD_NUMBER: _ClassVar[int]
    STYLE_FIELD_NUMBER: _ClassVar[int]
    ABC_SCORE_FIELD_NUMBER: _ClassVar[int]
    CHAIN_OF_THOUGHT_FIELD_NUMBER: _ClassVar[int]
    STEPS_FIELD_NUMBER: _ClassVar[int]
    CFG_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_PATH_FIELD_NUMBER: _ClassVar[int]
    model: str
    lyrics: str
    style: str
    abc_score: str
    chain_of_thought: ChainOfThought
    steps: int
    cfg: float
    seed: int
    output_path: str
    def __init__(self, model: _Optional[str] = ..., lyrics: _Optional[str] = ..., style: _Optional[str] = ..., abc_score: _Optional[str] = ..., chain_of_thought: _Optional[_Union[ChainOfThought, str]] = ..., steps: _Optional[int] = ..., cfg: _Optional[float] = ..., seed: _Optional[int] = ..., output_path: _Optional[str] = ...) -> None: ...

class ScoreRequest(_message.Message):
    __slots__ = ("model", "lyrics", "style", "chain_of_thought", "seed")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    LYRICS_FIELD_NUMBER: _ClassVar[int]
    STYLE_FIELD_NUMBER: _ClassVar[int]
    CHAIN_OF_THOUGHT_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    model: str
    lyrics: str
    style: str
    chain_of_thought: ChainOfThought
    seed: int
    def __init__(self, model: _Optional[str] = ..., lyrics: _Optional[str] = ..., style: _Optional[str] = ..., chain_of_thought: _Optional[_Union[ChainOfThought, str]] = ..., seed: _Optional[int] = ...) -> None: ...

class Progress(_message.Message):
    __slots__ = ("done", "total", "stage")
    DONE_FIELD_NUMBER: _ClassVar[int]
    TOTAL_FIELD_NUMBER: _ClassVar[int]
    STAGE_FIELD_NUMBER: _ClassVar[int]
    done: float
    total: float
    stage: str
    def __init__(self, done: _Optional[float] = ..., total: _Optional[float] = ..., stage: _Optional[str] = ...) -> None: ...

class SongResult(_message.Message):
    __slots__ = ("output_path", "duration_seconds", "seed", "abc_score", "metrics_json")
    OUTPUT_PATH_FIELD_NUMBER: _ClassVar[int]
    DURATION_SECONDS_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    ABC_SCORE_FIELD_NUMBER: _ClassVar[int]
    METRICS_JSON_FIELD_NUMBER: _ClassVar[int]
    output_path: str
    duration_seconds: float
    seed: int
    abc_score: str
    metrics_json: str
    def __init__(self, output_path: _Optional[str] = ..., duration_seconds: _Optional[float] = ..., seed: _Optional[int] = ..., abc_score: _Optional[str] = ..., metrics_json: _Optional[str] = ...) -> None: ...

class SongEvent(_message.Message):
    __slots__ = ("progress", "result")
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    progress: Progress
    result: SongResult
    def __init__(self, progress: _Optional[_Union[Progress, _Mapping]] = ..., result: _Optional[_Union[SongResult, _Mapping]] = ...) -> None: ...

class ScoreResult(_message.Message):
    __slots__ = ("abc_score", "seed", "metrics_json")
    ABC_SCORE_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    METRICS_JSON_FIELD_NUMBER: _ClassVar[int]
    abc_score: str
    seed: int
    metrics_json: str
    def __init__(self, abc_score: _Optional[str] = ..., seed: _Optional[int] = ..., metrics_json: _Optional[str] = ...) -> None: ...

class ScoreEvent(_message.Message):
    __slots__ = ("progress", "result")
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    progress: Progress
    result: ScoreResult
    def __init__(self, progress: _Optional[_Union[Progress, _Mapping]] = ..., result: _Optional[_Union[ScoreResult, _Mapping]] = ...) -> None: ...

class ListMusicModelsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class MusicModelInfo(_message.Message):
    __slots__ = ("id", "languages", "max_seconds")
    ID_FIELD_NUMBER: _ClassVar[int]
    LANGUAGES_FIELD_NUMBER: _ClassVar[int]
    MAX_SECONDS_FIELD_NUMBER: _ClassVar[int]
    id: str
    languages: _containers.RepeatedScalarFieldContainer[str]
    max_seconds: int
    def __init__(self, id: _Optional[str] = ..., languages: _Optional[_Iterable[str]] = ..., max_seconds: _Optional[int] = ...) -> None: ...

class ListMusicModelsReply(_message.Message):
    __slots__ = ("models",)
    MODELS_FIELD_NUMBER: _ClassVar[int]
    models: _containers.RepeatedCompositeFieldContainer[MusicModelInfo]
    def __init__(self, models: _Optional[_Iterable[_Union[MusicModelInfo, _Mapping]]] = ...) -> None: ...

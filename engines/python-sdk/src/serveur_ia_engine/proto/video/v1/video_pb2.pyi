from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class VideoMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    VIDEO_MODE_UNSPECIFIED: _ClassVar[VideoMode]
    VIDEO_MODE_TEXT: _ClassVar[VideoMode]
    VIDEO_MODE_FRAMES: _ClassVar[VideoMode]
    VIDEO_MODE_REFERENCES: _ClassVar[VideoMode]
    VIDEO_MODE_CONTINUATION: _ClassVar[VideoMode]
VIDEO_MODE_UNSPECIFIED: VideoMode
VIDEO_MODE_TEXT: VideoMode
VIDEO_MODE_FRAMES: VideoMode
VIDEO_MODE_REFERENCES: VideoMode
VIDEO_MODE_CONTINUATION: VideoMode

class Reference(_message.Message):
    __slots__ = ("path", "role")
    PATH_FIELD_NUMBER: _ClassVar[int]
    ROLE_FIELD_NUMBER: _ClassVar[int]
    path: str
    role: str
    def __init__(self, path: _Optional[str] = ..., role: _Optional[str] = ...) -> None: ...

class LoraWeight(_message.Message):
    __slots__ = ("path", "weight")
    PATH_FIELD_NUMBER: _ClassVar[int]
    WEIGHT_FIELD_NUMBER: _ClassVar[int]
    path: str
    weight: float
    def __init__(self, path: _Optional[str] = ..., weight: _Optional[float] = ...) -> None: ...

class VideoRequest(_message.Message):
    __slots__ = ("model", "mode", "prompt", "negative_prompt", "first_frame_path", "last_frame_path", "references", "audio_path", "continue_from_path", "loras", "width", "height", "frames", "fps", "steps", "seed", "guidance", "turbo", "output_path")
    MODEL_FIELD_NUMBER: _ClassVar[int]
    MODE_FIELD_NUMBER: _ClassVar[int]
    PROMPT_FIELD_NUMBER: _ClassVar[int]
    NEGATIVE_PROMPT_FIELD_NUMBER: _ClassVar[int]
    FIRST_FRAME_PATH_FIELD_NUMBER: _ClassVar[int]
    LAST_FRAME_PATH_FIELD_NUMBER: _ClassVar[int]
    REFERENCES_FIELD_NUMBER: _ClassVar[int]
    AUDIO_PATH_FIELD_NUMBER: _ClassVar[int]
    CONTINUE_FROM_PATH_FIELD_NUMBER: _ClassVar[int]
    LORAS_FIELD_NUMBER: _ClassVar[int]
    WIDTH_FIELD_NUMBER: _ClassVar[int]
    HEIGHT_FIELD_NUMBER: _ClassVar[int]
    FRAMES_FIELD_NUMBER: _ClassVar[int]
    FPS_FIELD_NUMBER: _ClassVar[int]
    STEPS_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    GUIDANCE_FIELD_NUMBER: _ClassVar[int]
    TURBO_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_PATH_FIELD_NUMBER: _ClassVar[int]
    model: str
    mode: VideoMode
    prompt: str
    negative_prompt: str
    first_frame_path: str
    last_frame_path: str
    references: _containers.RepeatedCompositeFieldContainer[Reference]
    audio_path: str
    continue_from_path: str
    loras: _containers.RepeatedCompositeFieldContainer[LoraWeight]
    width: int
    height: int
    frames: int
    fps: int
    steps: int
    seed: int
    guidance: float
    turbo: bool
    output_path: str
    def __init__(self, model: _Optional[str] = ..., mode: _Optional[_Union[VideoMode, str]] = ..., prompt: _Optional[str] = ..., negative_prompt: _Optional[str] = ..., first_frame_path: _Optional[str] = ..., last_frame_path: _Optional[str] = ..., references: _Optional[_Iterable[_Union[Reference, _Mapping]]] = ..., audio_path: _Optional[str] = ..., continue_from_path: _Optional[str] = ..., loras: _Optional[_Iterable[_Union[LoraWeight, _Mapping]]] = ..., width: _Optional[int] = ..., height: _Optional[int] = ..., frames: _Optional[int] = ..., fps: _Optional[int] = ..., steps: _Optional[int] = ..., seed: _Optional[int] = ..., guidance: _Optional[float] = ..., turbo: _Optional[bool] = ..., output_path: _Optional[str] = ...) -> None: ...

class Progress(_message.Message):
    __slots__ = ("done", "total", "stage")
    DONE_FIELD_NUMBER: _ClassVar[int]
    TOTAL_FIELD_NUMBER: _ClassVar[int]
    STAGE_FIELD_NUMBER: _ClassVar[int]
    done: float
    total: float
    stage: str
    def __init__(self, done: _Optional[float] = ..., total: _Optional[float] = ..., stage: _Optional[str] = ...) -> None: ...

class VideoResult(_message.Message):
    __slots__ = ("output_path", "width", "height", "frames", "fps", "seed", "duration_seconds", "metrics_json")
    OUTPUT_PATH_FIELD_NUMBER: _ClassVar[int]
    WIDTH_FIELD_NUMBER: _ClassVar[int]
    HEIGHT_FIELD_NUMBER: _ClassVar[int]
    FRAMES_FIELD_NUMBER: _ClassVar[int]
    FPS_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    DURATION_SECONDS_FIELD_NUMBER: _ClassVar[int]
    METRICS_JSON_FIELD_NUMBER: _ClassVar[int]
    output_path: str
    width: int
    height: int
    frames: int
    fps: int
    seed: int
    duration_seconds: float
    metrics_json: str
    def __init__(self, output_path: _Optional[str] = ..., width: _Optional[int] = ..., height: _Optional[int] = ..., frames: _Optional[int] = ..., fps: _Optional[int] = ..., seed: _Optional[int] = ..., duration_seconds: _Optional[float] = ..., metrics_json: _Optional[str] = ...) -> None: ...

class VideoEvent(_message.Message):
    __slots__ = ("progress", "result")
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    progress: Progress
    result: VideoResult
    def __init__(self, progress: _Optional[_Union[Progress, _Mapping]] = ..., result: _Optional[_Union[VideoResult, _Mapping]] = ...) -> None: ...

class ListVideoModelsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class VideoModelInfo(_message.Message):
    __slots__ = ("id", "modes", "frame_grid", "default_fps", "turbo", "loras")
    ID_FIELD_NUMBER: _ClassVar[int]
    MODES_FIELD_NUMBER: _ClassVar[int]
    FRAME_GRID_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_FPS_FIELD_NUMBER: _ClassVar[int]
    TURBO_FIELD_NUMBER: _ClassVar[int]
    LORAS_FIELD_NUMBER: _ClassVar[int]
    id: str
    modes: _containers.RepeatedScalarFieldContainer[VideoMode]
    frame_grid: str
    default_fps: int
    turbo: bool
    loras: bool
    def __init__(self, id: _Optional[str] = ..., modes: _Optional[_Iterable[_Union[VideoMode, str]]] = ..., frame_grid: _Optional[str] = ..., default_fps: _Optional[int] = ..., turbo: _Optional[bool] = ..., loras: _Optional[bool] = ...) -> None: ...

class ListVideoModelsReply(_message.Message):
    __slots__ = ("models",)
    MODELS_FIELD_NUMBER: _ClassVar[int]
    models: _containers.RepeatedCompositeFieldContainer[VideoModelInfo]
    def __init__(self, models: _Optional[_Iterable[_Union[VideoModelInfo, _Mapping]]] = ...) -> None: ...

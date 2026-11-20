from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class StageSettings(_message.Message):
    __slots__ = ("steps", "guidance")
    STEPS_FIELD_NUMBER: _ClassVar[int]
    GUIDANCE_FIELD_NUMBER: _ClassVar[int]
    steps: int
    guidance: float
    def __init__(self, steps: _Optional[int] = ..., guidance: _Optional[float] = ...) -> None: ...

class GenerateRequest(_message.Message):
    __slots__ = ("image_path", "views", "pipeline_type", "seed", "structure", "shape", "texture", "texture_size", "faces", "fov_degrees", "remove_background", "output_path")
    class ViewsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    IMAGE_PATH_FIELD_NUMBER: _ClassVar[int]
    VIEWS_FIELD_NUMBER: _ClassVar[int]
    PIPELINE_TYPE_FIELD_NUMBER: _ClassVar[int]
    SEED_FIELD_NUMBER: _ClassVar[int]
    STRUCTURE_FIELD_NUMBER: _ClassVar[int]
    SHAPE_FIELD_NUMBER: _ClassVar[int]
    TEXTURE_FIELD_NUMBER: _ClassVar[int]
    TEXTURE_SIZE_FIELD_NUMBER: _ClassVar[int]
    FACES_FIELD_NUMBER: _ClassVar[int]
    FOV_DEGREES_FIELD_NUMBER: _ClassVar[int]
    REMOVE_BACKGROUND_FIELD_NUMBER: _ClassVar[int]
    OUTPUT_PATH_FIELD_NUMBER: _ClassVar[int]
    image_path: str
    views: _containers.ScalarMap[str, str]
    pipeline_type: str
    seed: int
    structure: StageSettings
    shape: StageSettings
    texture: StageSettings
    texture_size: int
    faces: int
    fov_degrees: float
    remove_background: bool
    output_path: str
    def __init__(self, image_path: _Optional[str] = ..., views: _Optional[_Mapping[str, str]] = ..., pipeline_type: _Optional[str] = ..., seed: _Optional[int] = ..., structure: _Optional[_Union[StageSettings, _Mapping]] = ..., shape: _Optional[_Union[StageSettings, _Mapping]] = ..., texture: _Optional[_Union[StageSettings, _Mapping]] = ..., texture_size: _Optional[int] = ..., faces: _Optional[int] = ..., fov_degrees: _Optional[float] = ..., remove_background: _Optional[bool] = ..., output_path: _Optional[str] = ...) -> None: ...

class Progress(_message.Message):
    __slots__ = ("done", "total", "stage")
    DONE_FIELD_NUMBER: _ClassVar[int]
    TOTAL_FIELD_NUMBER: _ClassVar[int]
    STAGE_FIELD_NUMBER: _ClassVar[int]
    done: float
    total: float
    stage: str
    def __init__(self, done: _Optional[float] = ..., total: _Optional[float] = ..., stage: _Optional[str] = ...) -> None: ...

class GenerateResult(_message.Message):
    __slots__ = ("output_path", "stats_json")
    OUTPUT_PATH_FIELD_NUMBER: _ClassVar[int]
    STATS_JSON_FIELD_NUMBER: _ClassVar[int]
    output_path: str
    stats_json: str
    def __init__(self, output_path: _Optional[str] = ..., stats_json: _Optional[str] = ...) -> None: ...

class GenerateEvent(_message.Message):
    __slots__ = ("progress", "result")
    PROGRESS_FIELD_NUMBER: _ClassVar[int]
    RESULT_FIELD_NUMBER: _ClassVar[int]
    progress: Progress
    result: GenerateResult
    def __init__(self, progress: _Optional[_Union[Progress, _Mapping]] = ..., result: _Optional[_Union[GenerateResult, _Mapping]] = ...) -> None: ...

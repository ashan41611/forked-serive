from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict


# region generic payload structures


class VideoMetadata(BaseModel):
    organization_id: int
    project_id: int
    project_name: str
    video_id: int
    video_path: str
    video_fps: float
    source_language: str
    base_language: Optional[str] = None
    target_languages: List[str]
    character_limits: Dict[str, int] = {"ur": 50, "en": 50, "ar": 50}
    source_start_time: str = ""
    source_channel_id: int = 0
    source_channel_name: str = ""
    source_uri: str = ""

    model_config = ConfigDict(extra="allow")


class SpeechSegmentInfo(BaseModel):
    video_segment_id: int
    video_segment_ref_id: int
    id: int
    start_time: float
    end_time: float
    speaker_id: str
    transcription: str
    emotions: str


class BasePayload(BaseModel):
    media_localization_metadata: VideoMetadata

    def shared_dir_path(self):
        return "{}/{}/{}".format(self.media_localization_metadata.organization_id,
                                 self.media_localization_metadata.project_id,
                                 self.media_localization_metadata.video_id)


# endregion

# region Requests


class VideoProcessWorkflowRequest(BasePayload):
    model_config = ConfigDict(extra="allow")


class NewSegment(BaseModel):
    start_time: str
    end_time: str
    text: str
    speaker_id: str
    emotion: str


class Monologue(BaseModel):
    segments: List[NewSegment]


# TODO redundant class
class MonologueInfo(BaseModel):
    sentence_id: int
    translate_from: Monologue


class ModifiedMonologues(BaseModel):
    sentence_id: int
    context: List[MonologueInfo]


class RegenTranslationWorkflowRequest(BasePayload):
    translate_from: str
    modified_monologues: List[ModifiedMonologues] = []

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")


# endregion

# region Responses
class RegenTranslationResponse(RegenTranslationWorkflowRequest):
    translations: Dict[int, Any] = {}
    pass


class CompleteVideoProcessResponse(VideoProcessWorkflowRequest):
    sentences: List[Any] = []
    pass


class CallbackPayload(BaseModel):
    data: Union[BasePayload, CompleteVideoProcessResponse, RegenTranslationResponse]
    status: str
    error: Optional[str] = None
    additional_data: Dict[str, Any]

# endregion

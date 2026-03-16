import os
from dataclasses import dataclass
from enum import Enum
from typing import Dict


class Service(str, Enum):
    SPLITTER = "splitter"
    VOICE_ACTIVITY_DETECTOR = "voice_activity_detector"
    TRANSCRIBER = "transcriber"
    MEDIA_MONITORING_COORDINATOR = "media_monitoring_coordinator"
    LLM_TRANSCRIBER = "llm_transcriber"
    TRANSCRIPTION_NORMALIZER = "transcription_normalizer"
    EMOTION_DETECTOR = "emotion_detector"
    TRANSLATOR = "translator"
    TEXT_TO_SPEECH_CONVERTER = "text_to_speech_converter"
    AV_SYNCHRONIZER = "av_synchronizer"
    LIP_SYNCHRONIZER = "lip_synchronizer"
    UPSCALER = "upscaler"
    RE_TRANSLATOR = "re_translator"
    DIARIZER_AFTER_LLM = "diarizer_after_llm"

CONCURRENCY_LIMIT = int(os.getenv("CONCURRENCY_LIMIT", 2))

@dataclass
class ServiceConfig:
    address: str
    concurrency_limit: int


services_config: Dict[Service, ServiceConfig] = {
    Service.SPLITTER: ServiceConfig(
        address=os.path.expandvars(os.getenv("SPLITTER_ADDRESS")),
        concurrency_limit=CONCURRENCY_LIMIT
    ),
    Service.VOICE_ACTIVITY_DETECTOR: ServiceConfig(
        address=os.path.expandvars(os.getenv("VOICE_ACTIVITY_DETECTOR_ADDRESS")),
        concurrency_limit=CONCURRENCY_LIMIT
    ),
    Service.TRANSCRIBER: ServiceConfig(
        address=os.path.expandvars(os.getenv("TRANSCRIBER_ADDRESS")),
        concurrency_limit=1
    ),
    Service.LLM_TRANSCRIBER: ServiceConfig(
        address=os.path.expandvars(os.getenv("LLM_TRANSCRIBER_ADDRESS")),
        concurrency_limit=CONCURRENCY_LIMIT
    ),
    Service.TRANSCRIPTION_NORMALIZER: ServiceConfig(
        address=os.path.expandvars(os.getenv("TRANSCRIPTION_NORMALIZER_ADDRESS")),
        concurrency_limit=2
    ),
    Service.MEDIA_MONITORING_COORDINATOR: ServiceConfig(
        address=os.path.expandvars(os.getenv("MEDIA_MONITORING_COORDINATOR_ADDRESS")),
        concurrency_limit=CONCURRENCY_LIMIT
    ),
    Service.EMOTION_DETECTOR: ServiceConfig(
        address=os.path.expandvars(os.getenv("EMOTION_DETECTOR_ADDRESS")),
        concurrency_limit=2
    ),
    Service.TRANSLATOR: ServiceConfig(
        address=os.path.expandvars(os.getenv("TRANSLATOR_ADDRESS")),
        concurrency_limit=2
    ),
    Service.DIARIZER_AFTER_LLM: ServiceConfig(
        address=os.path.expandvars(os.getenv("DIARIZER_AFTER_LLM_ADDRESS")),
        concurrency_limit=2
    ),
    Service.TEXT_TO_SPEECH_CONVERTER: ServiceConfig(
        address=os.path.expandvars(os.getenv("TEXT_TO_SPEECH_CONVERTER_ADDRESS")),
        concurrency_limit=1
    ),
    Service.AV_SYNCHRONIZER: ServiceConfig(
        address=os.path.expandvars(os.getenv("AV_SYNCHRONIZER_ADDRESS")),
        concurrency_limit=1
    ),
    Service.LIP_SYNCHRONIZER: ServiceConfig(
        address=os.path.expandvars(os.getenv("LIP_SYNCHRONIZER_ADDRESS")),
        concurrency_limit=1
    ),
    Service.UPSCALER: ServiceConfig(
        address=os.path.expandvars(os.getenv("UPSCALER_ADDRESS")),
        concurrency_limit=1
    ),
    Service.RE_TRANSLATOR: ServiceConfig(
        address=os.path.expandvars(os.getenv("TRANSLATOR_ADDRESS")),  # Using same as TRANSLATOR_ADDRESS intentionally
        concurrency_limit=100
    ),
}

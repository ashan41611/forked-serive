from typing import Any, Dict, List, Optional, Union
from datetime import datetime
from pydantic import BaseModel, Field, ConfigDict
from enum import Enum


class Source(BaseModel):
    """Source information schema"""
    source_type: str
    source_channel_id: int
    source_channel_name: str
    source_uri: str
    source_id: str
    source_start_time: str
    source_video_fps: int
    source_language: str


class OutputStatus(BaseModel):
    """Output status schema"""
    status: int
    message: str = "success"

class DataSearchInfo(BaseModel):
    data_start_time: str
    data_end_time: str
    chunk_sr_no: int
    total_chunks: int

class Segment(BaseModel):
    """Segment details within a monologue"""
    start_time: str
    end_time: str
    text: str
    word_details: dict = {}

class Transcription(BaseModel):
    """Transcription details for a monologue"""
    text: str
    translation: str
    garbage_tag: bool
    significant_tag: str
    significance_reason: str
    category: List[str] = []
    speaker_id: int = -1
    speaker_name: str = ""
    sentiment: str
    word_details:dict = {}
    segments: List[Segment] = []


class Monologue(BaseModel):
    """Individual monologue schema"""
    monologue_uid: str
    start_time: str
    end_time: str
    transcription: Transcription

class TranscriptionOutput(BaseModel):
    """Main output schema for media monitoring"""
    org_id: int
    creation_time: str
    source: Source
    output_status: OutputStatus
    data_search_info: DataSearchInfo
    monologues: List[Monologue] = Field(default_factory=list)

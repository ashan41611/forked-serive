import argparse
import json
import logging.handlers
import os
import shutil
import uuid
from datetime import datetime, timedelta
from typing import Dict
from urllib.parse import urlparse
import pytz
import math
from captions.captions import DubbingCaptions
from sal.local_file_manager import LocalFileManager

from common.src.schemas import BasePayload, CompleteVideoProcessResponse, VideoMetadata
from common.src.output_schemas import TranscriptionOutput, Source, OutputStatus, Monologue, Transcription, Segment, DataSearchInfo
from media_monitoring_coordinator.src.brokers import kafka_writer

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
RECORD_BATCH_SIZE = int(os.getenv("RECORD_BATCH_SIZE", 10))
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)

SOURCE_TYPE = "video_local"


class VideoName:
    def __init__(self, date: str, time: str, id: int, name: str):
        self.source_start_time: str = date + " " + time
        self.source_channel_id: int = id
        self.source_channel_name: str = name


def parse_video_path(video_path):
    # Strip spaces and split to isolate the filename
    # s3://botwa/videos/2025-06-12_18:00:00_26_Express.mkv
    # http://10.0.0.25:5014/stream/any/path/2025-5-20_12:45:52_14_Ary_News.mp4

    video_path = video_path.strip()

    # Handle S3 or HTTP paths
    parsed_url = urlparse(video_path)
    filename = os.path.basename(parsed_url.path)

    # Split by underscore
    parts = filename.split("_")

    if len(parts) < 4:
        raise ValueError("Unexpected filename format")

    date = parts[0]  # '2025-5-20'
    time = parts[1]  # '12:45:52'
    id = int(parts[2])  # '14'

    # Join the remaining parts back together so multi-word channel names keep underscores
    name_with_ext = "_".join(parts[3:])  # 'Ary_News.mp4'
    name = name_with_ext.rsplit(".", 1)[0]  # Remove the extension

    return VideoName(date, time, id, name), filename

def to_abs(ts, base_time):
    try:
        return base_time + timedelta(seconds=float(ts))
    except Exception:
        return base_time


def message_payload(request_id: str, response_instance: CompleteVideoProcessResponse,
                    collection: DubbingCaptions) -> list[Dict]:
    # if need time in smpte
    # response_instance.sentences = smpte_converter.get_sentences_in_smpte(
    #     collection, response_instance.media_localization_metadata.video_fps)

    # if need time in float
    sentences = []
    for _, sent in collection.sentences.items():
        sentence = sent.to_json()
        sentences.append(sentence)
    response_instance.sentences = sentences

    video_path = response_instance.media_localization_metadata.video_path
    # parsed_info, file_name = parse_video_path(video_path)

    # Determine source_type and source_uri
    if "s3://" in video_path:
        source_type = "video_s3"
        # source_uri = "videos/" + file_name
    else:
        source_type = SOURCE_TYPE
        # source_uri = video_path

    # Create Source object
    source = Source(
        source_type=source_type,
        source_channel_id=response_instance.media_localization_metadata.source_channel_id,
        source_channel_name=response_instance.media_localization_metadata.source_channel_name,
        source_uri=response_instance.media_localization_metadata.source_uri,
        source_id=str(uuid.UUID(int=response_instance.media_localization_metadata.video_id)),
        source_start_time=response_instance.media_localization_metadata.source_start_time,
        source_video_fps=int(response_instance.media_localization_metadata.video_fps),
        source_language=response_instance.media_localization_metadata.source_language
    )

    # Create OutputStatus
    output_status = OutputStatus(
        status=200,
        message="success"
    )

    # Convert relative times to absolute timestamps using source_start_time
    try:
        base_time = datetime.strptime(response_instance.media_localization_metadata.source_start_time, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        base_time = datetime.fromisoformat(response_instance.media_localization_metadata.source_start_time)

    # Create Monologue objects
    monologues = []
    for sentence in response_instance.sentences:
        segment_data = sentence["transcription"]["segments"]
        
        # Extract speaker_id and emotion from first segment if available
        speaker_id = segment_data[0]["speaker_id"] if segment_data else -1
        emotion = segment_data[0]["emotion"] if segment_data else "unassigned"

        segments = []
        for seg in segment_data:
            start = to_abs(seg.get("start_time", seg.get("start")), base_time)
            end = to_abs(seg.get("end_time", seg.get("end")), base_time)
            text = seg.get("text") or seg.get("sentence") or seg.get("transcription") or ""
            word_details = seg.get("word_details") or seg.get("words") or {}

            segments.append(
                Segment(
                    start_time=str(start) if start is not None else "",
                    end_time=str(end) if end is not None else "",
                    text=text,
                    word_details=word_details
                )
            )
        
        # Create Transcription object
        transcription = Transcription(
            text=sentence["transcription"]["_text"],
            translation="",  # Empty as per the JSON sample
            garbage_tag=False,
            significant_tag="",
            significance_reason="",
            category=[],
            speaker_id=speaker_id,
            speaker_name="",
            sentiment="neutral",
            word_details={},
            segments=segments
        )
        
        abs_start = to_abs(sentence["start_time"], base_time).strftime("%Y-%m-%d %H:%M:%S")
        abs_end = to_abs(sentence["end_time"], base_time).strftime("%Y-%m-%d %H:%M:%S")

        # Create Monologue object
        monologue = Monologue(
            monologue_uid=str(uuid.uuid4()),
            start_time=abs_start,
            end_time=abs_end,
            transcription=transcription
        )
        
        monologues.append(monologue)

    # Create base TranscriptionOutput
    base_output = TranscriptionOutput(
        org_id=response_instance.media_localization_metadata.organization_id,
        creation_time=datetime.now(pytz.timezone('Asia/Karachi')).strftime("%Y-%m-%d %H:%M:%S"),
        source=source,
        output_status=output_status,
        data_search_info=DataSearchInfo(
            data_start_time=response_instance.media_localization_metadata.source_start_time,
            data_end_time=response_instance.media_localization_metadata.source_start_time,
            chunk_sr_no=0,
            total_chunks=0
        ),
        monologues=[]
    )

    payloads = []
    num_monologues = len(monologues)
    
    if num_monologues == 0:
        # Create payload with empty monologues
        payload_dict = base_output.model_dump()
        payloads.append(payload_dict)
        return payloads

    # Chunk monologues using RECORD_BATCH_SIZE
    chunk_sr_no = 1
    total_chunks = math.ceil(num_monologues / RECORD_BATCH_SIZE)
    for i in range(0, num_monologues, RECORD_BATCH_SIZE):
        chunk_monologues = monologues[i:i + RECORD_BATCH_SIZE]

        data_search_info = DataSearchInfo(
            data_start_time=chunk_monologues[0].start_time,
            data_end_time=chunk_monologues[-1].end_time,
            chunk_sr_no=chunk_sr_no,
            total_chunks=total_chunks
        )
        chunk_sr_no += 1
        
        # Create a new output with chunked monologues
        chunked_output = TranscriptionOutput(
            org_id=base_output.org_id,
            creation_time=base_output.creation_time,
            source=base_output.source,
            output_status=base_output.output_status,
            data_search_info=data_search_info,
            monologues=chunk_monologues
        )
        
        payload_dict = chunked_output.model_dump()
        payloads.append(payload_dict)

    return payloads


def db_communicator(request_id: str, data: BasePayload) -> str:
    logger.info("{} Main called. Args passed".format(request_id))

    local_manager = LocalFileManager()

    # Get vocal file from shared storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    llm_transcribed_file_in_shared = "{}/llm_transcriber_data/{}_llm_transcribed.json".format(
        shared_dir, data.media_localization_metadata.video_id)
    llm_transcribed_file_path = "media_monitoring_coordinator_data/{}_transcribed.json".format(
        data.media_localization_metadata.video_id)

    local_manager.get_file(llm_transcribed_file_in_shared, llm_transcribed_file_path)

    logger.debug("{} transcribed json downloaded into container".format(request_id))

    with open(llm_transcribed_file_path, "r", encoding="utf-8") as file:
        json_data = json.load(file)

    collection = DubbingCaptions.from_json(json_data)

    # Create a VideoMetadata instance
    meta_data = data.media_localization_metadata
    video_name = os.path.basename(meta_data.source_uri)
    logger.info("testing the output of the postprocessor {} Meta data: {}".format(request_id, meta_data.model_dump_json()))
    video_metadata = VideoMetadata(
        organization_id=meta_data.organization_id, project_id=meta_data.project_id, project_name=meta_data.project_name,
        video_id=meta_data.video_id, video_path=meta_data.video_path, video_fps=meta_data.video_fps,
        source_language=meta_data.source_language, base_language=meta_data.base_language,
        target_languages=meta_data.target_languages, source_start_time=meta_data.source_start_time,
        source_channel_id=meta_data.source_channel_id, source_channel_name=meta_data.source_channel_name,
        source_uri=video_name)

    # Now create a BasePayload using the metadata
    response = CompleteVideoProcessResponse(media_localization_metadata=video_metadata)

    payloads = message_payload(request_id, response, collection)

    for payload in payloads:
        kafka_writer(request_id, payload)

    # Specify the path where you want to save the file
    json_file_path = os.path.join(
        "media_monitoring_coordinator_data", f"{data.media_localization_metadata.video_id}_response.json")

    # Write JSON data to the file
    with open(json_file_path, "w", encoding="utf-8") as json_file:
        json.dump(payloads, json_file, indent=4, ensure_ascii=False)

    logger.info("{} News response json created".format(request_id))

    response_json_file_path_in_shared = "{}/{}".format(shared_dir, json_file_path)
    local_manager.upload_file(json_file_path, response_json_file_path_in_shared)

    # Upload Output
    os.remove(llm_transcribed_file_path)

    cleanup_data(request_id, data)

    logger.info("{} Sending status report to request manager after data writer".format(request_id))

    return response_json_file_path_in_shared

def cleanup_data(request_id: str, data: BasePayload):
    # Get vocal file from shared storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    splitter_dir = "{}/splitter_data".format(shared_dir)
    voice_activity_detector_dir = "{}/voice_activity_detector_data".format(shared_dir)
    llm_transcriber_dir = "{}/llm_transcriber_data".format(shared_dir)

    try:
        shutil.rmtree(splitter_dir, ignore_errors=True)
        shutil.rmtree(voice_activity_detector_dir, ignore_errors=True)
        shutil.rmtree(llm_transcriber_dir, ignore_errors=True)
    except Exception as e:
        logger.error("{} Error deleting files from shared storage: {}".format(request_id, e))
        return

    logger.info("{} All processed files deleted from shared storage".format(request_id))


if __name__ == "__main__":
    # Initialize the parser
    parser = argparse.ArgumentParser()

    # Add arguments
    parser.add_argument("--request_id", type=str, required=True)
    parser.add_argument("--organization_id", type=int, required=True)
    parser.add_argument("--project_id", type=int, required=True)
    parser.add_argument("--project_name", type=str, required=True)
    parser.add_argument("--video_id", type=int, required=True)
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--video_fps", type=float, required=True)
    parser.add_argument("--source_language", type=str, required=True)
    parser.add_argument("--base_language", type=str, required=True)
    parser.add_argument("--target_languages", nargs='+', type=str, required=True)

    # Parse the arguments
    args = parser.parse_args()

    video_metadata = VideoMetadata(organization_id=args.organization_id, project_id=args.project_id,
                                   project_name=args.project_name, video_id=args.video_id, video_path=args.video_path,
                                   video_fps=args.video_fps, source_language=args.source_language,
                                   base_language=args.base_language, target_languages=args.target_languages)
    payload = BasePayload(media_localization_metadata=video_metadata)

    db_communicator(args.request_id, payload)

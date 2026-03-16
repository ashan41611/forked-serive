import argparse
import json
import logging.handlers
import os
import uuid
from typing import Dict
import shutil
from urllib.parse import urlparse

from sal.local_file_manager import LocalFileManager

from common.src.schemas import BasePayload, CallbackPayload, CompleteVideoProcessResponse, VideoMetadata
from media_monitoring_coordinator.src.brokers import kafka_writer
from media_monitoring_coordinator.src.data_postprocessor import parse_video_path

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)

SOURCE_TYPE = "video_local"


def message_payload(
        request_id: str, response_instance: CompleteVideoProcessResponse, error_data: CallbackPayload) -> list[Dict]:
    data = {
        "source": response_instance.media_localization_metadata.model_dump(),
        "monologues": ""
    }

    video_path = response_instance.media_localization_metadata.video_path
    video_path = video_path.strip()
    # parsed_info, file_name = parse_video_path(video_path)

    # Add parsed_info attributes into data["source"]
    # for arg, value in vars(parsed_info).items():
    #     data["source"][arg] = value

    # parsed_url = urlparse(video_path)
    # file_name = os.path.basename(parsed_url.path)

    data["source"]["source_start_time"] = response_instance.media_localization_metadata.source_start_time
    data["source"]["source_channel_id"] = response_instance.media_localization_metadata.source_channel_id
    data["source"]["source_channel_name"] = response_instance.media_localization_metadata.source_channel_name

    data["source"]["video_id"] = str(uuid.UUID(int=response_instance.media_localization_metadata.video_id))

    if "s3" in video_path:
        data["source"]["source_type"] = "video_s3"
        # data["source"]["video_path"] = "videos/" + file_name
    else:
        data["source"]["source_type"] = SOURCE_TYPE
        # data["source"]["video_path"] = video_path.split("/stream/")[-1]

    # TODO put actual error msg in message
    data["output_status"] = {
        "status": error_data.status,
        "message": error_data.error
    }

    data["creation_time"] = data["source"]["source_start_time"]

    error_payloads = []
    error_payload = {"data": data}
    error_payloads.append(error_payload)
    return error_payloads


def error_communicator(request_id: str, data: CallbackPayload) -> str:
    logger.info("{} Main called. Args passed".format(request_id))

    local_manager = LocalFileManager()

    # Get vocal file from shared storage
    shared_dir = "/workspace/shared/{}".format(data.data.shared_dir_path())

    # Create a VideoMetadata instance
    meta_data = data.data.media_localization_metadata
    video_metadata = VideoMetadata(
        organization_id=meta_data.organization_id, project_id=meta_data.project_id, project_name=meta_data.project_name,
        video_id=meta_data.video_id, video_path=meta_data.video_path, video_fps=meta_data.video_fps,
        source_language=meta_data.source_language, base_language=meta_data.base_language,
        target_languages=meta_data.target_languages, source_start_time=meta_data.source_start_time,
        source_channel_id=meta_data.source_channel_id, source_channel_name=meta_data.source_channel_name,
        source_uri=meta_data.source_uri)

    # Now create a BasePayload using the metadata
    response = CompleteVideoProcessResponse(media_localization_metadata=video_metadata)

    payload = message_payload(request_id, response, data)

    kafka_writer(request_id, payload)

    # Specify the path where you want to save the file
    json_file_path = os.path.join(
        "media_monitoring_coordinator_data", f"{data.data.media_localization_metadata.video_id}_response.json")

    # Write JSON data to the file
    with open(json_file_path, "w", encoding="utf-8") as json_file:
        json.dump(payload, json_file, indent=4, ensure_ascii=False)

    logger.info("{} News response json created".format(request_id))

    response_json_file_path_in_shared = "{}/{}".format(shared_dir, json_file_path)
    local_manager.upload_file(json_file_path, response_json_file_path_in_shared)

    cleanup_data(request_id, data.data)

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

    error_communicator(args.request_id, payload)

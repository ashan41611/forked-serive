import argparse
import logging.handlers
import os

from faster_whisper import BatchedInferencePipeline, WhisperModel
from sal import LocalFileManager

from common.src.schemas import BasePayload, VideoMetadata

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)


def generate_whole_transcription(audio_file, video_id):
    model_path = "/root/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3"

    # Run on GPU with FP16
    model = WhisperModel(model_path, device="cuda", compute_type="int8", local_files_only=True)

    # batched moel for faster transcription, downside language auto-detect
    batched_model = BatchedInferencePipeline(model=model)
    segments, info = batched_model.transcribe(audio_file, batch_size=4)

    transcription_file_path = f"transcriber_data/{video_id}_whole.txt"

    with open(transcription_file_path, "w") as file:
        for segment in segments:
            file.write(segment.text + "\n")

    return transcription_file_path


def whole_transcriber(request_id: str, data: BasePayload):
    logger.info("{} Main called. Args passed".format(request_id))

    local_manager = LocalFileManager()

    # Get vocal file from shared storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    vocal_file_path_in_shared = "{}/splitter_data/{}_vocal.wav".format(shared_dir,
                                                                       data.media_localization_metadata.video_id)
    vocal_file_path = "transcriber_data/{}_vocal.wav".format(data.media_localization_metadata.video_id)

    local_manager.get_file(vocal_file_path_in_shared, vocal_file_path)

    # create whole transcription
    logger.info("{} Whole Transcription Started".format(request_id))

    whole_text_file_path = generate_whole_transcription(
        vocal_file_path, data.media_localization_metadata.video_id)

    logger.info("{} Whole Transcription Done".format(request_id))

    # Upload the generated txt file to shared storage
    os.remove(vocal_file_path)

    whole_text_path_in_shared = "{}/{}".format(shared_dir, whole_text_file_path)
    local_manager.upload_file(whole_text_file_path, whole_text_path_in_shared)

    return whole_text_path_in_shared


if __name__ == "__main__":
    # Initialize the parser
    parser = argparse.ArgumentParser()

    # Add arguments
    parser.add_argument("--request_id", type=str, required=True)
    parser.add_argument("--organization_id", type=str, required=True)
    parser.add_argument("--project_id", type=str, required=True)
    parser.add_argument("--project_name", type=str, required=True)
    parser.add_argument("--video_id", type=str, required=True)
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--video_fps", type=float, required=True)
    parser.add_argument("--source_language", type=str, required=True)
    parser.add_argument("--target_languages", nargs='+', type=str, required=True)

    # Parse the arguments
    args = parser.parse_args()

    video_metadata = VideoMetadata(organization_id=args.organization_id, project_id=args.project_id,
                                   project_name=args.project_name, video_id=args.video_id, video_path=args.video_path,
                                   video_fps=args.video_fps, source_language=args.source_language,
                                   target_languages=args.target_languages)

    payload = BasePayload(media_localization_metadata=video_metadata)

    whole_transcriber(args.request_id, payload)

import argparse
import json
import logging.handlers
import os
import traceback

import ffmpeg
from captions.captions import DubbingCaptions
from sal.local_file_manager import LocalFileManager

from common.src.schemas import BasePayload, VideoMetadata
from emotion_detector.src import emotion_detector

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)


def parse_rttm(request_id, rttm_file_path):
    segments = []
    with open(rttm_file_path, "r") as file:
        for line in file:
            parts = line.strip().split()
            start_time = float(parts[3])
            duration = float(parts[4])
            segments.append((start_time, duration))
    logger.info("{} Rttm parsed".format(request_id))
    return segments


def cut_audio_segments(request_id, input_audio, output_folder, segments):
    logger.info("{} Audio cutting started".format(request_id))
    for idx, (start_time, duration) in enumerate(segments):
        output_path = f"{output_folder}/segment_{idx + 1}.wav"
        try:
            ffmpeg.input(
                input_audio, ss=start_time, t=duration).output(
                output_path, acodec="pcm_s16le", ar=16000).global_args(
                '-loglevel', 'error').run(overwrite_output=True, capture_stderr=True)
        except Exception as e:
            logger.critical("{} Error in audio cutting: {}".format(request_id, e))
            logger.critical(traceback.format_exc())
    logger.info("{} Audio cutting done".format(request_id))


def audio_cutter(request_id: str, data: BasePayload):
    logger.info("{} Segmentor Called. Args passed".format(request_id))

    local_manager = LocalFileManager()

    # Get audio file from shared storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    audio_file_in_shared = "{}/splitter_data/{}_audio.wav".format(shared_dir, data.media_localization_metadata.video_id)
    audio_file_path = "emotion_detector_data/{}_audio.wav".format(data.media_localization_metadata.video_id)

    local_manager.get_file(audio_file_in_shared, audio_file_path)

    logger.info("{} Audio downloaded".format(request_id))

    # TODO use after 1st breaking json and call emotion detector before 2nd division of stage 3
    transcribed_json_path_in_shared = "{}/transcription_normalizer_data/{}_transcribed.json".format(
        shared_dir, data.media_localization_metadata.video_id)
    transcribed_json_path = "emotion_detector_data/{}_transcribed.json".format(data.media_localization_metadata.video_id)

    local_manager.get_file(transcribed_json_path_in_shared, transcribed_json_path)

    logger.info("{} json downloaded".format(request_id))

    with open(transcribed_json_path, "r") as file:
        json_data = json.load(file)

    collection = DubbingCaptions.from_json(json_data)

    rttm_file_path = "emotion_detector_data/{}_diarized.rttm".format(data.media_localization_metadata.video_id)
    collection.create_transcription_rttm_from_segments(rttm_file_path=rttm_file_path)

    output_folder = "emotion_detector_data/{}_segments".format(data.media_localization_metadata.video_id)
    os.makedirs(output_folder, exist_ok=True)

    segments = parse_rttm(request_id, rttm_file_path)
    cut_audio_segments(request_id, audio_file_path, output_folder, segments)

    os.remove(rttm_file_path)
    os.remove(audio_file_path)
    os.remove(transcribed_json_path)

    logger.info("{} Audio segment creation done, Emotion detector about to be called".format(request_id))

    modified_json_path_in_shared = emotion_detector.emotion_identifier(request_id, data)

    return modified_json_path_in_shared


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

    audio_cutter(args.request_id, payload)

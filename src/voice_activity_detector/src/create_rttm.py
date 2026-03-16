import argparse
import json
import logging.handlers
import os
from pathlib import Path

import torch
from captions.captions import DubbingCaptions, Sentence
from pyannote.audio import Pipeline
from pyannote.audio.pipelines import VoiceActivityDetection
from sal.local_file_manager import LocalFileManager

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


def get_speech_segments(pipeline: Pipeline, audio_file: str) -> list:
    """
    Applies the voice_activity_detector model from the pipeline to get speech segments.
    """
    voice_activity_detector_pipe = VoiceActivityDetection(segmentation=pipeline._segmentation.model)

    voice_activity_detector_pipe.instantiate({
        "min_duration_on": 0.0,             # drop too-short speech
        "min_duration_off": 0.0             # fill short gaps
    })

    speech_tl = voice_activity_detector_pipe(audio_file).get_timeline().support()

    speech_segments = [(s.start, s.end) for s in speech_tl]

    return speech_segments


def generate_rttm(audio_file: str, request_id: str, collection: DubbingCaptions) -> DubbingCaptions:
    try:
        huggingface_token = os.getenv("HUGGINGFACE_AUTH_TOKEN")
    except:
        raise ValueError("Must give HUGGINGFACE_AUTH_TOKEN")

    # get access to pyannote pre-trained model from huggingface
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=huggingface_token)

    logger.info("{} Pyannote pipeline loaded".format(request_id))

    # send pipeline to GPU
    pipeline.to(torch.device("cuda:0"))

    # Get speech segments using voice_activity_detector only
    speech_segments = get_speech_segments(pipeline, audio_file)

    for start, end in speech_segments:
        sentence = Sentence(start_time=start, end_time=end)
        collection.add_sentence(sentence)

    logger.info("{} voice_activity_detector result saved into Dubbing caption object".format(request_id))

    return collection


def rttm_creator(request_id: str, data: BasePayload):
    logger.info("{} Main called. Args passed".format(request_id))

    local_manager = LocalFileManager()

    # Get vocal file from shared storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    vocal_file_in_shared = "{}/splitter_data/{}_vocal.wav".format(shared_dir, data.media_localization_metadata.video_id)
    vocal_file_path = "voice_activity_detector_data/{}_vocal.wav".format(data.media_localization_metadata.video_id)

    local_manager.get_file(vocal_file_in_shared, vocal_file_path)

    logger.debug("{} Vocals downloaded into container".format(request_id))

    collection = DubbingCaptions(data.media_localization_metadata.organization_id,
                                 data.media_localization_metadata.project_id, data.media_localization_metadata.video_id,
                                 Path(data.media_localization_metadata.video_path).stem,
                                 data.media_localization_metadata.target_languages)

    collection = generate_rttm(vocal_file_path, request_id, collection)

    output_dict = collection.to_json()

    # Upload Output
    os.remove(vocal_file_path)

    # Specify the path where you want to save the file
    json_file_path = os.path.join("voice_activity_detector_data",
                                  f"{data.media_localization_metadata.video_id}_voice_activity_detector.json")

    # Write JSON data to the file
    with open(json_file_path, "w") as json_file:
        json.dump(output_dict, json_file, indent=4)

    logger.info("{} voice_activity_detector json created".format(request_id))

    local_manager.upload_file(json_file_path, "{}/{}".format(shared_dir, json_file_path))

    logger.info("{} Sending status report to request manager after voice_activity_detector".format(request_id))

    return json_file_path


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

    rttm_creator(args.request_id, payload)

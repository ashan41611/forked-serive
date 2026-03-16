import argparse
import json
import logging.handlers
import os
import shutil
import traceback

from captions.captions import DubbingCaptions, Emotion
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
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


def emotion_identifier(request_id: str, data: BasePayload):
    logger.info("{} Emotion main called. Args passed".format(request_id))

    # Alternative: iic/emotion2vec_plus_seed, iic/emotion2vec_plus_base, iic/emotion2vec_plus_large and iic/emotion2vec_base_finetuned
    inference_pipeline = pipeline(task=Tasks.emotion_recognition,
                                  model="/root/.cache/modelscope/hub/iic/emotion2vec_plus_seed/")

    # Get segment paths
    path = "emotion_detector_data/{}_segments".format(data.media_localization_metadata.video_id)
    segments = sorted(os.listdir(path))

    # Load JSON file containing transcription data
    local_manager = LocalFileManager()
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())
    json_path_in_shared = "{}/transcription_normalizer_data/{}_transcribed.json".format(
        shared_dir, data.media_localization_metadata.video_id)
    json_path = "emotion_detector_data/{}_transcribed.json".format(data.media_localization_metadata.video_id)

    local_manager.get_file(json_path_in_shared, json_path)

    with open(json_path, "r") as json_file:
        json_data = json.load(json_file)

    collection = DubbingCaptions.from_json(json_data)

    logger.info("{} Emotion analysis started".format(request_id))

    for segment in segments:
        segment_path = os.path.join(path, segment)
        try:
            rec_result = inference_pipeline(segment_path, output_dir="./outputs", granularity="utterance",
                                            extract_embedding=False)

            # Extract segment number, labels, and scores
            segment_number = rec_result[0]["key"].split("_")[1]
            labels = rec_result[0]["labels"]
            scores = rec_result[0]["scores"]

            # Find the index of the highest score
            max_index = scores.index(max(scores))

            # Get the emotion with the highest score
            if "/" in labels[max_index]:
                highest_emotion = labels[max_index].split("/")[1]
            else:
                highest_emotion = "unassigned"

            # Update dialogue with detected emotion
            # TODO check, + reduce time complexity
            segment_counter = 0
            try:
                for sentence_id, sentence in collection.sentences.items():
                    for segment_id, segment in sentence.transcription.segments.items():
                        segment_counter += 1

                        # When the count reaches the specified segment number, assign emotion
                        if segment_counter == int(segment_number):
                            segment.emotion = Emotion(highest_emotion)
                            break
            except:
                logger.critical("{} Segment {} not found.".format(request_id, segment_number))
                logger.critical(traceback.format_exc())

        except Exception as e:
            logger.critical("Segment path currently working on {}".format(segment_path))
            logger.critical("Exception inferring emotions {}".format(e))
            logger.critical(traceback.format_exc())

    # Save modified JSON data
    modified_json = collection.to_json()

    with open(json_path, "w") as json_file:
        json.dump(modified_json, json_file, ensure_ascii=False, indent=4)

    modified_json_path_in_shared = "{}/{}".format(shared_dir, json_path)

    local_manager.upload_file(json_path, modified_json_path_in_shared)

    logger.info("{} Emotion analysis Done. Transcribed Json updated".format(request_id))

    # Clean up segment folder
    shutil.rmtree(path)
    os.remove(json_path)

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

    emotion_identifier(args.request_id, payload)

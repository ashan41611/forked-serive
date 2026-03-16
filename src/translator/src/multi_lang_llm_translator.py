import argparse
import json
import logging.handlers
import os

from captions.captions import DubbingCaptions
from sal.local_file_manager import LocalFileManager

from common.src import smpte_converter
from common.src.schemas import BasePayload, VideoMetadata, CompleteVideoProcessResponse
from translator.src.llm_translator import translate_to_language
from translator.src.translation_normalizer import normalize_translations

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
        logging.StreamHandler()]
)

# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)


def llm_translator(request_id: str, data: BasePayload):
    """
    Takes in source (language) srt and creates a translated srt
    This is the main function of script, runs when script initialized
    takes in the arguments
    Downloads:
    source srt
    whole text file
    Creates a translated srt for each target language
    uploads created srt
    """
    logger.info("{} Args parsed".format(request_id))

    local_manager = LocalFileManager()

    # Get whole transcribed text File From Shared Storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    # Get transcribed json From Shared Storage
    json_in_shared = "{}/emotion_detector_data/{}_transcribed.json".format(shared_dir,
                                                                           data.media_localization_metadata.video_id)
    json_path = "translator_data/{}_transcribed.json".format(data.media_localization_metadata.video_id)

    local_manager.get_file(json_in_shared, json_path)

    with open(json_path, "r", encoding="utf-8") as file:
        json_file = json.load(file)

    transcription_captions = DubbingCaptions.from_json(json_file)

    additional_data = {}
    # Perform translation
    if data.media_localization_metadata.base_language is not None:
        all_languages = [data.media_localization_metadata.base_language] + data.media_localization_metadata.target_languages
    else:
        all_languages = data.media_localization_metadata.target_languages

    for target_language in all_languages:
        seed, system_fingerprint = translate_to_language(request_id, data.media_localization_metadata.source_language,
                                                         target_language, transcription_captions)
        logger.info("{} {} Received translation from LLM".format(request_id, target_language))

        additional_data[target_language] = {"seed": seed, "system_fingerprint": system_fingerprint}

    # Perform translation normalization
    normalize_translations(request_id, transcription_captions, data, all_languages)

    # Specify the path where you want to save the file
    translated_json_path = "translator_data/{}_translated.json".format(data.media_localization_metadata.video_id)

    # Write JSON data to the file
    captions_json = transcription_captions.to_json()
    with open(translated_json_path, "w") as json_file:
        json.dump(captions_json, json_file, ensure_ascii=False, indent=4)

    local_manager.upload_file(translated_json_path, "{}/{}".format(shared_dir, translated_json_path))

    response = CompleteVideoProcessResponse(**data.model_dump())
    # TODO: need to replace this with sentences.to_json() or sentences.values().to_json()
    response.sentences = smpte_converter.get_sentences_in_smpte(transcription_captions,
                                                                data.media_localization_metadata.video_fps)

    return response, additional_data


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

    llm_translator(args.request_id, payload)

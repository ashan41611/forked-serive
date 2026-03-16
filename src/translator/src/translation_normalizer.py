import logging.handlers
import math
import os
import traceback

from captions.captions import DubbingCaptions

from common.src.schemas import BasePayload
from translator.src.broken_translator import split_dialogue_openai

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


def normalize_translations(request_id: str, transcription_captions: DubbingCaptions, data: BasePayload,
                           all_languages: list) -> None:
    """
    Normalizes translations by breaking down long segments into smaller chunks based on character limits.
    
    Args:
        request_id (str): The request ID for logging purposes
        transcription_captions (DubbingCaptions): The captions containing translations to normalize
        data (BasePayload): The payload containing metadata including target languages and character limits
    """
    for language in all_languages:
        lang_char_limit = data.media_localization_metadata.character_limits.get(language, 50)

        for sent_id, sentence in transcription_captions.sentences.items():
            try:
                for _, translated_seg in sentence.translation[language].segments.items():
                    if len(translated_seg.text) > lang_char_limit:
                        chunk_count = math.ceil(len(translated_seg.text) / lang_char_limit)
                        broken_translations = split_dialogue_openai(translated_seg, chunk_count)
                        sentence.normalize_translations(broken_translations, language)

            except Exception as e:
                logger.error(
                    "{} Exception in translation normalization. Skipping sentence id: {}, language: {}. {}".format(
                        request_id, sent_id, language, e))
                logger.error(traceback.format_exc())

    logger.info("{} Translations normalized onto sentences".format(request_id))

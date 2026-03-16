import logging.handlers
import os
import random
import time
import traceback
from enum import IntEnum
from typing import List

import tiktoken
from captions.captions import DubbingCaptions, Segment, SegmentsInfo
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel

from common.src.gemini_configuration import configure_genai
from common.src.enums import ApiType, ModelSelection
from common.src.utils import MiscUtils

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

MAX_RETRIES = 3
RETRY_DELAY = 15

MODEL_SELECTION = os.getenv("MODEL_SELECTION")

if MODEL_SELECTION == ModelSelection.GEMINI:
    GEMINI_MODEL = os.getenv("GEMINI_MODEL")

    API_TYPE = os.getenv("API_TYPE")

    if API_TYPE == ApiType.GEMINI_DEVELOPER:
        GEMINI_IDENTIFIER = os.getenv("GEMINI_API_KEY")
    elif API_TYPE == ApiType.VERTEX:
        GEMINI_IDENTIFIER = os.getenv("VERTEXAI_PROJECT_ID")

elif MODEL_SELECTION == ModelSelection.GPT:
    GPT_MODEL = os.getenv("GPT_MODEL")
    OPENAI_IDENTIFIER = os.getenv("OPENAI_API_KEY")


class TokenLimit(IntEnum):
    GEMINI = 5000
    GPT = 7000


class TranslationSegment(BaseModel):
    original_text: str
    translated_text: str
    segment_id: int


class TranslationData(BaseModel):
    segments: List[TranslationSegment]


def clean_response_text(s):
    s = s.replace("\n", "")
    if s.startswith("ny```json"):
        s = s[len("ny```json"):].lstrip()
    if s.endswith("```"):
        s = s[:-3].rstrip()
    return s


def get_encoding(model_name, retries=5, delay=2):
    for attempt in range(1, retries + 1):
        try:
            encoding = tiktoken.encoding_for_model(model_name)
            return encoding
        except Exception as e:
            logger.error(f"Attempt {attempt} failed for model '{model_name}': {e}")
            logger.error(traceback.format_exc())
            if attempt < retries:
                time.sleep(delay)
            else:
                logger.critical(f"Failed to get encoding for model '{model_name}' after {retries} attempts.")
                logger.critical(traceback.format_exc())
                raise
    return None


def chunk_transcription(token_limit: int, captions: DubbingCaptions):
    # Process captions in chunks to handle token limits

    # TODO use a tokenizer used by gemini (vertex ai sdk ?)
    encoding = get_encoding("gpt-4o")

    # Group sentences into chunks based on token limit
    current_chunk = []
    current_tokens = 0
    chunks = []

    for sentence_id, sentence in captions.sentences.items():
        tokens = len(encoding.encode(sentence.transcription._text))
        if current_tokens + tokens > token_limit and current_chunk:
            chunks.append(current_chunk)
            current_chunk = []
            current_tokens = 0
        current_chunk.append((sentence_id, sentence))
        current_tokens += tokens

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def gpt_prompt(request_id, source_lang_string, target_lang_string, context):
    max_retries = 3
    retry_delay = 15
    seed = random.randint(1000, 9999)
    model_name = "gpt-4o"
    logger.info("{} Generated Seed: {}".format(request_id, seed))

    prompt = f"""
    Translate the following segments from {source_lang_string} to {target_lang_string}. 
    Consider the context of each segment and maintain consistency in translation.
    
    Context:
    {context.model_dump_json(indent=2)}
    
    Instructions:
    1. Translate each segment while maintaining the original meaning and context
    2. Keep translations concise and natural in {target_lang_string}
    3. Ensure translations are consistent with surrounding segments
    4. If a segment cannot be translated, mark it as "Not Translated"
    5. Return the response in the same structured format as the input
    """

    system_prompt = f"""
    You are an expert translator specializing in {source_lang_string} to {target_lang_string} translation.
    Your translations should be natural, contextually appropriate, and maintain the original meaning.
    You will receive input in a structured JSON format and should return your translations in the same format.
    """
    # call open ai api prompt
    client = OpenAI()

    for attempt in range(1, max_retries + 1):

        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                seed=seed,
                max_tokens=16384
            )

            usage = completion.usage

            # Clean and validate JSON response
            cleaned_text = clean_response_text(completion.choices[0].message.content)

            response = TranslationData.model_validate_json(cleaned_text)

            return response, seed, completion.system_fingerprint, usage

        except Exception as e:
            logger.error(f"Attempt {attempt} failed for model '{model_name}': {e}")
            logger.error(traceback.format_exc())

            if attempt < max_retries:
                logger.info(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
            else:
                logger.critical(f"Failed to get valid JSON response from Gemini after {max_retries} retries")
                logger.critical(traceback.format_exc())

    return None


def gemini_prompt(request_id: str, source_lang_string: str, target_lang_string: str, context: TranslationData):
    max_retries = MAX_RETRIES
    retry_delay = RETRY_DELAY

    model_name = GEMINI_MODEL

    prompt = f"""
        You are an expert translator specializing in {source_lang_string} to {target_lang_string} translation.
        Your translations should be natural, contextually appropriate, and maintain the original meaning.
        You will receive input in a structured JSON format and should return your translations in the same format.

        Translate the following segments from {source_lang_string} to {target_lang_string}.
        Consider the context of each segment and maintain consistency in translation.

        Context:
        {context.model_dump_json(indent=2)}

        Instructions:
        1. Translate each segment while maintaining the original meaning and context
        2. Keep translations concise and natural in {target_lang_string}
        3. Ensure translations are consistent with surrounding segments
        4. If a segment cannot be translated, mark it as "Not Translated"
        5. Return the response in the same structured format as the input
        """

    contents = [
        types.Content(
            role="user",
            parts=[
                genai.types.Part.from_text(text=prompt),
            ],
        ),
    ]

    generation_config = types.GenerateContentConfig(
        temperature=0.3,
        top_p=0.95,
        top_k=64 if API_TYPE == ApiType.GEMINI_DEVELOPER else 24,
        response_mime_type="application/json",
        response_schema=genai.types.Schema(
            type=genai.types.Type.OBJECT,
            required=["segments"],
            properties={
                "segments": genai.types.Schema(
                    type=genai.types.Type.ARRAY,
                    items=genai.types.Schema(
                        type=genai.types.Type.OBJECT,
                        required=["original_text", "translated_text", "segment_id"],
                        properties={
                            "original_text": genai.types.Schema(
                                type=genai.types.Type.STRING,
                            ),
                            "translated_text": genai.types.Schema(
                                type=genai.types.Type.STRING,
                            ),
                            "segment_id": genai.types.Schema(
                                type=genai.types.Type.STRING,
                            ),
                        },
                    ),
                ),
            },
        ),
    )

    for attempt in range(1, max_retries + 1):
        completion = None
        try:
            client = configure_genai(GEMINI_IDENTIFIER)
            completion = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=generation_config
            )

            usage = completion.usage_metadata

            if completion.text is None:
                raise Exception("Received 'None' response from Gemini")

            # Clean and validate JSON response
            cleaned_text = clean_response_text(completion.text)

            response = TranslationData.model_validate_json(cleaned_text)

            return response, usage

        except Exception as e:
            if completion is not None:
                logger.error(f"{request_id} Data from LLM: {completion.text}")
            else:
                logger.error(f"{request_id} Translation generation failed before completion object was set.")
            logger.error(f"{request_id} Attempt {attempt} failed for model '{model_name}': {e}")
            logger.error(traceback.format_exc())

            if attempt < max_retries:
                logger.info(f"{request_id} Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
            else:
                logger.critical(
                    f"{request_id} Failed to get valid JSON response from Gemini after {max_retries} retries")
                logger.critical(traceback.format_exc())

    return None


def translate_to_language(request_id: str, source_lang: str, target_lang: str, captions: DubbingCaptions):
    source_lang_string = MiscUtils.get_language_string(source_lang)
    target_lang_string = MiscUtils.get_language_string(target_lang)

    # chunking logic
    chunks = chunk_transcription(token_limit=TokenLimit.GEMINI, captions=captions)

    seed = -1
    system_fingerprint = -1

    # Process each chunk
    total_prompt_tokens = 0
    total_thoughts_tokens = 0
    total_candidates_tokens = 0
    cache_tokens_details = []
    # TODO make return from gpt same as gemini
    for chunk in chunks:
        # Create structured context
        context_segments = [
            TranslationSegment(
                original_text=sentence.transcription._text,
                translated_text="",
                segment_id=sentence_id
            )
            for sentence_id, sentence in chunk
        ]
        context = TranslationData(segments=context_segments)

        if MODEL_SELECTION == ModelSelection.GPT:
            # GPT Translation
            response, seed, system_fingerprint, usage = gpt_prompt(
                request_id, source_lang_string, target_lang_string, context)

            total_prompt_tokens += usage.prompt_tokens or 0
            total_candidates_tokens += usage.candidates_tokens or 0

        elif MODEL_SELECTION == ModelSelection.GEMINI:
            # Gemini Translation
            response, usage = gemini_prompt(request_id, source_lang_string, target_lang_string, context)

            # Accumulate counts
            total_prompt_tokens += usage.prompt_token_count or 0
            total_thoughts_tokens += usage.thoughts_token_count or 0
            total_candidates_tokens += usage.candidates_token_count or 0

            # Accumulate details
            if usage.cache_tokens_details is not None:
                cache_tokens_details.extend(usage.cache_tokens_details)

        # Update captions with translations
        if response is None:
            logger.warning(
                f"{request_id} No translation response received for context: {context.model_dump()}, skipping translation update.")
        else:
            for translation in response.segments:
                try:
                    if translation.segment_id not in captions.sentences:
                        logger.warning(f"{request_id} Segment ID {translation.segment_id} not found in captions.")
                        continue

                    # TODO: Captions lib needs to have a method that provides sentence level timestamps
                    last_segment_id = len(captions.sentences[translation.segment_id].transcription.segments)

                    sentence_start_time = captions.sentences[translation.segment_id].transcription.segments[
                        1].start_time
                    sentence_end_time = captions.sentences[translation.segment_id].transcription.segments[
                        last_segment_id].end_time

                    segment_info = SegmentsInfo()
                    segment_info.add_segment(
                        Segment(translation.translated_text, sentence_start_time, sentence_end_time))
                    captions.sentences[translation.segment_id].translation[target_lang] = segment_info

                except Exception as e:
                    logger.error(f"{request_id} Error processing translation segment_id={translation.segment_id}: {e}")
                    logger.error(traceback.format_exc())

        # Mark untranslated segments
        for sentence_id, _ in chunk:
            # ensure captions in future does not add target_lang automatically
            if sentence_id in captions.sentences and target_lang not in captions.sentences[sentence_id].translation:
                segment_info = SegmentsInfo()
                segment = Segment("Not Translated")
                segment.start_time = captions.sentences[sentence_id].start_time
                segment.end_time = captions.sentences[sentence_id].end_time
                segment_info.add_segment(segment)
                captions.sentences[sentence_id].translation[target_lang] = segment_info

    logger.info("{} Translation input prompt tokens: {}".format(request_id, total_prompt_tokens))
    logger.info("{} Translation cache token details: {}".format(request_id, cache_tokens_details))
    logger.info("{} Translation thought tokens: {}".format(request_id, total_thoughts_tokens))
    logger.info("{} Translation output tokens: {}".format(request_id, total_candidates_tokens))

    return seed, system_fingerprint

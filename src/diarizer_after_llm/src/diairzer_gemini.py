import argparse
import json
import logging.handlers
import os
import re
import shutil
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Union

import ffmpeg
from captions.captions import DubbingCaptions, Sentence
from google import genai
from google.genai import types
from google.genai.types import File, Part
from sal.local_file_manager import LocalFileManager

from common.src import smpte_converter
from common.src.enums import ApiType
from common.src.gemini_configuration import configure_genai
from common.src.schemas import BasePayload, CompleteVideoProcessResponse, VideoMetadata

# Logging setup
LOGGING_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS", "http://localhost"))
LOGGING_LEVEL = os.getenv("LOGGING_LEVEL", "INFO").upper()
logging_level = getattr(logging, LOGGING_LEVEL, logging.INFO)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.handlers.HTTPHandler(LOGGING_ADDRESS, "/log", "POST"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)

GEMINI_MODEL = os.getenv("GEMINI_MODEL")
API_TYPE = os.getenv("API_TYPE")

MAX_RETRIES = 3
RETRY_DELAY = 15

if API_TYPE == ApiType.GEMINI_DEVELOPER:
    GEMINI_IDENTIFIER = os.getenv("GEMINI_API_KEY")
elif API_TYPE == ApiType.VERTEX:
    GEMINI_IDENTIFIER = os.getenv("VERTEXAI_PROJECT_ID")


class FiveMinData:
    def __init__(self):
        self.sentences_without_speaker: Dict[int:Sentence] = {}
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.offset: float = -1.0
        self.audio: Any = None
        self.relative_sentence_end_time: float = -1.0


def process_audio_file(request_id: str, audio_path: str) -> Part:
    # Read the audio file as bytes
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    logger.info(f"{request_id} Read audio file: {audio_path}")

    audio_msg = types.Part.from_bytes(
        data=audio_bytes,
        mime_type="audio/mpeg",
    )
    return audio_msg


def upload_to_gemini(request_id: str, client: genai.Client, path: str) -> File:
    """Uploads an audio file to Google Gemini AI."""
    max_retries = 3
    retry_delay = 15

    for i in range(1, max_retries + 1):
        try:
            file = client.files.upload(file=path)
            logger.info(f"{request_id} Uploaded file '{file.display_name}' as: {file.uri}")
            return file
        except Exception as e:
            # TODO if still fails after all retries return a fail or something so that returns an empty payload but no error
            if i < max_retries:
                logger.error("{} Failed to upload file {} to Gemini: {} on try: {}".format(request_id, path, e, i))
                logger.error(traceback.format_exc())
                time.sleep(retry_delay)
            else:
                logger.critical("{} Failed to upload file {} to gemini after {} retries".format(request_id,
                                                                                                path, max_retries))
                logger.critical(traceback.format_exc())
                raise
    return file


def populate_captions(request_id: str, all_sents: Dict[int, Sentence], data: BasePayload) -> dict:
    """Processes captions and translations, then saves them as JSON and SRT files."""
    try:
        collection = DubbingCaptions(
            organization_id=data.media_localization_metadata.organization_id,
            project_id=data.media_localization_metadata.project_id,
            video_id=data.media_localization_metadata.video_id,
            video_name=Path(data.media_localization_metadata.video_path).stem,
            translation_languages=data.media_localization_metadata.target_languages
        )

        for id, sentence in all_sents.items():
            collection.add_sentence(sentence)

        final_json_path = save_collection_to_json(request_id, collection, data.media_localization_metadata.video_id)

        return final_json_path
    except Exception as e:
        logger.critical("{} Error processing captions {}".format(request_id, e))
        logger.critical(traceback.format_exc())
        raise


def save_collection_to_json(request_id: str, collection: DubbingCaptions, video_id: str):
    """Saves the collection as a JSON file."""
    json_file_path = f"diarizer_after_llm_data/{video_id}_llm_diarized.json"
    with open(json_file_path, "w", encoding="utf-8") as json_file:
        json.dump(collection.to_json(), json_file, ensure_ascii=False, indent=4)
        logger.info("{} Saved JSON file: ".format(request_id, json_file_path))
    return json_file_path


def get_audio_duration(file_path):
    """Returns the duration of an audio file."""
    probe = ffmpeg.probe(file_path)
    return float(probe["format"]["duration"])


def clean_gemini_response_text(s):
    s = s.replace("\n", "")
    if s.startswith("ny```json"):
        s = s[len("ny```json"):].lstrip()
    if s.endswith("```"):
        s = s[:-3].rstrip()
    return s


def add_offset(dialogue, offset_minutes):
    # TODO account for cases where the time shifts beyond an hour
    offset = timedelta(minutes=offset_minutes)

    dialogue.start_time = (datetime.strptime(dialogue.start_time, "%M:%S.%f") + offset).strftime("%M:%S.%f")[:-3]
    dialogue.end_time = (datetime.strptime(dialogue.end_time, "%M:%S.%f") + offset).strftime("%M:%S.%f")[:-3]

    return dialogue


def create_audio_segment(input_file, output_file, start_time, end_time) -> float:
    (ffmpeg.input(input_file, ss=start_time, to=end_time)
     .output(output_file, acodec='libmp3lame', audio_bitrate='32k', map_metadata='-1', reset_timestamps=1)
     .run(overwrite_output=True))

    return get_audio_duration(output_file)


def get_diarization_from_gemini(request_id: str, uploaded_file: Union[File, Part], segment_data: list[dict],
                                client: genai.Client, data: BasePayload, max_speaker_id: int) -> Dict:
    """Get response from Gemini with retry mechanism and JSON validation."""

    max_retries = MAX_RETRIES
    retry_delay = RETRY_DELAY  # seconds

    diarization_prompt = f"""
    You are given a set of dialogue entries from an audio drama. Each entry already includes:
    - a unique dialogue_id,
    - start_time,
    - end_time, and
    - dialogue_text.

    IMPORTANT: You must NOT alter, split, merge, re-interpret, or modify **any** of these entries. 
    This includes:
    - Do not correct typos or grammar.
    - Do not adjust start_time or end_time.
    - Do not group or separate any dialogues.
    - Do not change or remove any dialogue_id.
    - Do not add or remove any dialogue entries.

    Your only task is to assign a new `speaker_id` to each dialogue **as-is**.
    There are exactly {len(segment_data)} dialogue entries in the input.
    Your output must contain exactly {len(segment_data)} JSON objects. If not, the output is invalid.

    Speaker ID format:
    - Use `speaker_{max_speaker_id+1}`, `speaker_{max_speaker_id+2}`, `speaker_{max_speaker_id+3}`, and so on.
    - Assign `speaker_S` to any dialogue spoken by a **singer**.

    The number of dialogues in your output MUST exactly match the input. Each output entry should correspond to exactly one original entry, without change.

    Here is the input:
    {segment_data}
    """

    contents = [diarization_prompt, uploaded_file]

    generation_config = types.GenerateContentConfig(
        temperature=1,
        thinking_config=types.ThinkingConfig(thinking_budget=32768, include_thoughts=True),
        response_mime_type="application/json",
        response_schema=genai.types.Schema(
            type=genai.types.Type.OBJECT,
            properties={
                "dialogues": genai.types.Schema(
                    type=genai.types.Type.ARRAY,
                    items=genai.types.Schema(
                        type=genai.types.Type.OBJECT,
                        required=["dialogue_id", "speaker_id"],
                        properties={
                            "dialogue_id": genai.types.Schema(
                                type=genai.types.Type.NUMBER,
                            ),
                            "speaker_id": genai.types.Schema(
                                type=genai.types.Type.STRING,
                            ),
                        },
                    ),
                ),
            },
        ),
    )

    for i in range(1, max_retries + 1):
        response_text = None
        try:
            completion = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=generation_config
            )

            usage = completion.usage_metadata

            response_text = completion.text

            # check 0: response is none
            if response_text is None:
                raise Exception("Received 'None' response from Gemini")

            # Clean and validate JSON response
            cleaned_text = clean_gemini_response_text(response_text)

            # check 1
            valid_json_response = json.loads(cleaned_text)  # Validate JSON

            return valid_json_response, usage

        except json.JSONDecodeError as e:
            logger.debug("{} Gemini transcription response: {}".format(request_id, response_text))
            logger.error(f"{request_id} Failed to parse JSON response from Gemini on try {i}: {e}")
            logger.error(traceback.format_exc())
            if i < max_retries:
                logger.info(f"{request_id} Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
            else:
                logger.critical(
                    f"{request_id} Failed to get valid JSON response from Gemini after {max_retries} retries")
                logger.critical(traceback.format_exc())
                raise

        except Exception as e:
            logger.debug("{} Gemini transcription response: {}".format(request_id, response_text))
            logger.error(f"{request_id} Unexpected error getting response from Gemini on try {i}: {e}")
            logger.error(traceback.format_exc())
            if i < max_retries:
                logger.info(f"{request_id} Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
            else:
                logger.critical(f"{request_id} Failed to get response from Gemini after {max_retries} retries")
                logger.critical(traceback.format_exc())
                raise

    return None


def parse_subtitle(request_id, segment_transcription_json, five_min_data: FiveMinData):
    """Parses transcript text into structured subtitle data."""

    for _, item in enumerate(segment_transcription_json["dialogues"]):
        try:
            dialogue_id = item['dialogue_id']

            speaker_id = item['speaker_id']

            five_min_data.sentences_without_speaker[dialogue_id].speaker_id = speaker_id

        except Exception as e:
            logger.error("{} for item:{} error:{}".format(request_id, item, e))
            logger.error(traceback.format_exc())


def find_max_speaker_id(request_id: str, response_json: dict, max_speaker_num: int) -> int:
    """Finds the maximum speaker ID in the response JSON."""
    for item in response_json["dialogues"]:
        speaker = item['speaker_id']
        # Extract number using regex
        match = re.search(r'speaker_(\d+)', speaker)
        if match:
            speaker_num_str = match.group(1)
            if speaker_num_str.isdigit():
                speaker_num = int(speaker_num_str)
                max_speaker_num = max(max_speaker_num, speaker_num)
            else:
                continue
    return max_speaker_num


def process_audio(request_id: str, data: BasePayload):
    """Main function to process audio for transcription and translation."""
    local_manager = LocalFileManager()

    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    vocal_file_in_shared = "{}/splitter_data/{}_vocal.mp3".format(shared_dir, data.media_localization_metadata.video_id)
    vocal_file_path = "diarizer_after_llm_data/{}_vocal.mp3".format(data.media_localization_metadata.video_id)

    local_manager.get_file(vocal_file_in_shared, vocal_file_path)

    transcribed_json_in_shared = "{}/translator_data/{}_translated.json".format(
        shared_dir, data.media_localization_metadata.video_id)
    transcribed_json_path = "diarizer_after_llm_data/{}_translated.json".format(data.media_localization_metadata.video_id)

    local_manager.get_file(transcribed_json_in_shared, transcribed_json_path)

    with open(transcribed_json_path, "r", encoding="utf-8") as file:
        json_data = json.load(file)

    collection = DubbingCaptions.from_json(json_data)

    output_folder = "diarizer_after_llm_data/{}_chunks".format(data.media_localization_metadata.video_id)
    os.makedirs(output_folder, exist_ok=True)

    # FOR EVERY 300 SECONDS CREATE A NEW JSON
    offset = 0
    five_min_data_list = []
    start_id = 1
    total_prompt_tokens = 0
    total_thoughts_tokens = 0
    total_candidates_tokens = 0
    all_prompt_tokens_details = []
    cache_tokens_details = []
    max_speaker_id = 0
    sentences_without_speakers = {}
    dict_of_all_sentences = {}
    for sent_id, sentence in collection.sentences.items():
        relative_sentence_end_time = sentence.end_time - offset
        sentences_without_speakers[sent_id] = sentence

        if relative_sentence_end_time >= 300 or sent_id == len(collection.sentences):
            # Create a subdirectory for the segment
            five_min_data = FiveMinData()
            five_min_data.sentences_without_speaker = sentences_without_speakers
            segment_dir = os.path.join(output_folder, str(sent_id))
            os.makedirs(segment_dir, exist_ok=True)

            segment_data = []
            for id, sentence in collection.sentences.items():
                if start_id <= id <= sent_id:
                    segment_data.append({
                        "dialogue_id": id,
                        "start_time": round(sentence.start_time - offset, 2),
                        "end_time": round(sentence.end_time - offset, 2),
                        "dialogue_text": sentence.transcription._text
                    })
                if id >= sent_id:
                    break

            start_id = sent_id + 1

            segment_file = os.path.join(segment_dir, "segment_data.json")
            with open(segment_file, 'w') as outfile:
                json.dump(segment_data, outfile, indent=4)

            # CUT VOCAL FILE ACCORDING TO NEW JSON TIMESTAMPS
            output_file = "{}/segment_{}.mp3".format(segment_dir, sent_id)
            exact_chunk_duration = create_audio_segment(vocal_file_path, output_file, offset, sentence.end_time)

            five_min_data.start_time = offset
            five_min_data.end_time = offset + exact_chunk_duration
            five_min_data.offset = offset
            logger.debug("{} Five min offset value: {}".format(request_id, offset))

            # TODO client should be configured within retry block
            client = configure_genai(GEMINI_IDENTIFIER)

            if API_TYPE == ApiType.GEMINI_DEVELOPER:
                audio_data = upload_to_gemini(request_id, client, output_file)
            elif API_TYPE == ApiType.VERTEX:
                audio_data = process_audio_file(request_id, output_file)

            five_min_data.audio = audio_data

            # CREATE AN OBJECT
            five_min_data_list.append(five_min_data)

            offset += exact_chunk_duration

            five_min_data.relative_sentence_end_time = relative_sentence_end_time

            response, usage = get_diarization_from_gemini(request_id, audio_data, segment_data, client, data, max_speaker_id)

            # Accumulate counts
            total_prompt_tokens += usage.prompt_token_count or 0
            total_thoughts_tokens += usage.thoughts_token_count or 0
            total_candidates_tokens += usage.candidates_token_count or 0

            # Accumulate details
            if usage.prompt_tokens_details is not None:
                all_prompt_tokens_details.extend(usage.prompt_tokens_details)

            # Accumulate details
            if usage.cache_tokens_details is not None:
                cache_tokens_details.extend(usage.cache_tokens_details)

            max_speaker_id = find_max_speaker_id(request_id, response, max_speaker_id)

            # Parse responses to fill sents without speaker with speaker
            parse_subtitle(request_id, response, five_min_data)

            dict_of_all_sentences.update(five_min_data.sentences_without_speaker)

            five_min_data.sentences_without_speaker = {}

    logger.info("{} diarization input prompt tokens: {}".format(request_id, total_prompt_tokens))
    logger.info("{} diarization input prompt details: {}".format(request_id, all_prompt_tokens_details))
    logger.info("{} diarization cache token details: {}".format(request_id, cache_tokens_details))
    logger.info("{} diarization thought tokens: {}".format(request_id, total_thoughts_tokens))
    logger.info("{} diarization output tokens: {}".format(request_id, total_candidates_tokens))

    # Save transcriptions
    final_json_path = populate_captions(request_id, dict_of_all_sentences, data)

    # Get vocal file from shared storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    transcribed_json_path_in_shared = "{}/{}".format(shared_dir, final_json_path)

    local_manager.upload_file(final_json_path, transcribed_json_path_in_shared)

    # Clean up segment folder
    shutil.rmtree(segment_dir)
    os.remove(vocal_file_path)

    logger.info(f"{request_id} llm diarization complete. temp dir cleaned up.")

    response = CompleteVideoProcessResponse(**data.model_dump())
    # TODO: need to replace this with sentences.to_json() or sentences.values().to_json()

    with open(final_json_path, "r", encoding="utf-8") as file:
        json_file = json.load(file)
    transcription_captions = DubbingCaptions.from_json(json_file)
    response.sentences = smpte_converter.get_sentences_in_smpte(transcription_captions,
                                                                data.media_localization_metadata.video_fps)
    os.remove(final_json_path)

    return response, final_json_path


if __name__ == "__main__":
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

    process_audio(args.request_id, payload)

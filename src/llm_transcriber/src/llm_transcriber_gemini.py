import argparse
import json
import logging.handlers
import os
import shutil
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Union

import ffmpeg
from captions.captions import DubbingCaptions, Segment, SegmentsInfo, Sentence
from common.src.enums import ApiType
from common.src.gemini_configuration import configure_genai
from common.src.schemas import BasePayload, VideoMetadata
from common.src.utils import MiscUtils, TimeUtils
from google import genai
from google.genai import types
from google.genai.types import File, Part
from sal.local_file_manager import LocalFileManager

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

SUS_LONG_DIALOGUE_DURATION = 30  # seconds
SUS_LOW_CHARACTER_PER_SECOND = 1  # characters per second
EXCEED_CHUNK_ALLOWED_TIME = 15  # seconds
MAX_RETRIES = 3
RETRY_DELAY = 15

if API_TYPE == ApiType.GEMINI_DEVELOPER:
    GEMINI_IDENTIFIER = os.getenv("GEMINI_API_KEY")
elif API_TYPE == ApiType.VERTEX:
    GEMINI_IDENTIFIER = os.getenv("VERTEXAI_PROJECT_ID")


class FiveMinData:
    def __init__(self):
        self.timestamps: List[tuple] = []
        self.ms_timestamps: List[tuple] = []
        self.transcription: Dict[tuple:str] = {}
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
                logger.error(f"Failed to upload file {path} to Gemini: {e} on try: {i}")
                logger.error(traceback.format_exc())
                time.sleep(retry_delay)
            else:
                logger.critical("Failed to upload file {} to gemini after {} retries".format(path, max_retries))
                logger.critical(traceback.format_exc())
                raise
    return file


def negative_time_check(start_time: float, end_time: float) -> None:
    # Checks on time e.g. end time should always be bigger than start time

    if end_time < start_time:
        raise ValueError(f"End time: {end_time} is smaller than Start time: {start_time}")

    return None


def time_cap_check(end_time: float, five_min_data: FiveMinData) -> float:
    # Allow end_time to be max some second beyond relative end time
    if end_time > five_min_data.relative_sentence_end_time + EXCEED_CHUNK_ALLOWED_TIME:
        raise ValueError(
            f"End time {end_time} exceeds allowed buffer {EXCEED_CHUNK_ALLOWED_TIME} seconds beyond relative end time {five_min_data.relative_sentence_end_time}.")

    # Clamp end_time to relative end time
    end_time = min(end_time, five_min_data.relative_sentence_end_time)
    end_time = TimeUtils.seconds_to_ms(end_time)

    return end_time


def long_time_check(start_time: float, end_time: float, text: str) -> None:
    # Check if the time difference is too long
    duration = end_time - start_time

    if (duration > SUS_LONG_DIALOGUE_DURATION
            and len(text) / duration < SUS_LOW_CHARACTER_PER_SECOND
            and text not in ["Music", "music", "میوزک", "موسیقی"]):
        raise ValueError(f"Time difference is too long: {duration} seconds for text: {text}")

    return None


def populate_captions(request_id, five_min_data_list, data):
    """Processes captions and translations, then saves them as JSON and SRT files."""
    try:
        collection = DubbingCaptions(
            organization_id=data.media_localization_metadata.organization_id,
            project_id=data.media_localization_metadata.project_id,
            video_id=data.media_localization_metadata.video_id,
            video_name=Path(data.media_localization_metadata.video_path).stem,
            translation_languages=data.media_localization_metadata.target_languages
        )

        for five_min_data in five_min_data_list:
            for (start_time, end_time), transcription in five_min_data.transcription.items():
                if transcription == ".":
                    continue

                sentence = Sentence(start_time=start_time, end_time=end_time)
                collection.add_sentence(sentence)

                sentence.transcription = create_segments_info(transcription, start_time, end_time)

        final_json_path = save_collection_to_json(request_id, collection, data.media_localization_metadata.video_id)

        return final_json_path
    except Exception as e:
        logger.critical("{} Error processing captions {}".format(request_id, e))
        logger.critical(traceback.format_exc())
        raise


def create_segments_info(text: str, start_time: float, end_time: float) -> SegmentsInfo:
    """Creates a SegmentsInfo object with a single segment."""
    segment = Segment(text)
    segment.start_time = start_time
    segment.end_time = end_time
    segments_info = SegmentsInfo()
    segments_info.add_segment(segment)
    return segments_info


def save_collection_to_json(request_id: str, collection: DubbingCaptions, video_id: str):
    """Saves the collection as a JSON file."""
    json_file_path = f"llm_transcriber_data/{video_id}_llm_transcribed.json"
    with open(json_file_path, "w", encoding="utf-8") as json_file:
        json.dump(collection.to_json(), json_file, ensure_ascii=False, indent=4)
        logger.info("{} Saved JSON file: ".format(request_id, json_file_path))
    return json_file_path


def split_audio(input_file, output_dir, segment_length):
    """Splits audio into segments of specified length."""

    output_pattern = os.path.join(output_dir, "segment_%03d.mp3")

    try:
        ffmpeg.input(input_file).output(
            output_pattern,
            acodec="libmp3lame",
            f="segment",
            segment_time=segment_length,
            reset_timestamps=1,
            map="0:a",
            map_metadata="-1",
        ).global_args('-loglevel', 'error').run(overwrite_output=True, capture_stdout=True, capture_stderr=True)

    except ffmpeg.Error as e:
        # TODO send error back no code continue
        logger.critical("FFmpeg error: {}".format(e.stderr.decode()))
        logger.critical(traceback.format_exc())
        raise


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


def parse_subtitle(request_id, segment_transcription_json, five_min_data, offset: float):
    """Parses transcript text into structured subtitle data."""

    for t, item in enumerate(segment_transcription_json):
        try:
            # Extract timestamp and transcription
            text = item['transcription']
            start_time = TimeUtils.smpte_to_seconds(item["start_time"]) + offset
            end_time = TimeUtils.smpte_to_seconds(item["end_time"]) + offset

            # Handle empty <transcription> case
            if text == "<transcription>":
                text = "."
                pass

            # TODO also if i < len(five_min_data.timestamps):
            five_min_data.transcription[(start_time, end_time)] = text
        except Exception as e:
            logger.error("{} for item:{} error:{}".format(request_id, item, e))
            logger.error(traceback.format_exc())


def add_offset(dialogue, offset_minutes):
    # TODO account for cases where the time shifts beyond an hour
    offset = timedelta(minutes=offset_minutes)

    dialogue.start_time = (datetime.strptime(dialogue.start_time, "%M:%S.%f") + offset).strftime("%M:%S.%f")[:-3]
    dialogue.end_time = (datetime.strptime(dialogue.end_time, "%M:%S.%f") + offset).strftime("%M:%S.%f")[:-3]

    return dialogue


def create_audio_segment(input_file, output_file, start_time, end_time) -> float:
    (ffmpeg.input(input_file, ss=start_time, to=end_time)
     .output(output_file, acodec='libmp3lame', audio_bitrate='32k', map_metadata='-1', reset_timestamps=1)
     .global_args('-loglevel', 'error').run(overwrite_output=True, capture_stderr=True))

    return get_audio_duration(output_file)


def upload_chunk_response(request_id: str, video_id: int, retry: int, five_min_data: FiveMinData, data: BasePayload,
                          text: str) -> None:
    response_text_path = f"llm_transcriber_data/{video_id}_{retry}_{five_min_data.start_time}_llm_transcribed.txt"
    with open(response_text_path, "w", encoding="utf-8") as txt_file:
        txt_file.write(text)
        logger.info("{} Saved TXT file: {}".format(request_id, response_text_path))

    # Get vocal file from shared storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    valid_json_response_path_in_shared = "{}/{}".format(shared_dir, response_text_path)

    file_manager = LocalFileManager()
    file_manager.upload_file(response_text_path, valid_json_response_path_in_shared)

    os.remove(response_text_path)


def get_transcription_from_gemini(request_id: str, uploaded_file: Union[File, Part], five_min_data: FiveMinData,
                                  client: genai.Client, data: BasePayload) -> Dict:
    """Get response from Gemini with retry mechanism and JSON validation."""
    source_lang_string = MiscUtils.get_language_string(data.media_localization_metadata.source_language)

    max_retries = MAX_RETRIES
    retry_delay = RETRY_DELAY  # seconds

    extra_instruction = ""
    if data.media_localization_metadata.source_language == "ur":
        extra_instruction = "Use Urdu alphabets only."

    transcription_prompt = """
        You are an expert transcriber of Urdu

        Transcribe the following audio in Urdu Nastaleeq without skipping any dialogue. Use only Urdu alphabets for transcription.
        Only output the start_time (in minutes and seconds only), end_time (in minutes and seconds only) and transcript, do not rephrase the instructions.
        Pay Special attention to timestamps, be as precise as possible with the timestamps, recheck timestamps before submitting.

        Output Format:
        You must return the output in this JSON schema:
        Return: list[{"start_time":str, "end_time":str, "transcription": str}]
        """

    contents = [transcription_prompt, uploaded_file]

    config_params = {
        "temperature": 0.4,
        "top_p": 0.95,
        "top_k": 64 if API_TYPE == ApiType.GEMINI_DEVELOPER else 24,
        "response_mime_type": "application/json",
    }
    
    if API_TYPE == ApiType.VERTEX:
        config_params["audio_timestamp"] = True

    generation_config = types.GenerateContentConfig(
        **config_params,
        response_schema=genai.types.Schema(
            type=genai.types.Type.OBJECT,
            properties={
                "items": genai.types.Schema(
                    type=genai.types.Type.ARRAY,
                    items=genai.types.Schema(
                        type=genai.types.Type.OBJECT,
                        required=["start_time", "end_time", "transcription"],
                        properties={
                            "start_time": genai.types.Schema(
                                type=genai.types.Type.STRING,
                            ),
                            "end_time": genai.types.Schema(
                                type=genai.types.Type.STRING,
                            ),
                            "transcription": genai.types.Schema(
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

            upload_chunk_response(request_id, data.media_localization_metadata.video_id, i, five_min_data, data,
                                  response_text)

            # Clean and validate JSON response
            cleaned_text = clean_gemini_response_text(response_text)

            # check 1
            valid_json_response = json.loads(cleaned_text)  # Validate JSON

            # check 2: negative time
            # check 3: out of chunk time
            # check 4: long time rejection
            for _, item in enumerate(valid_json_response['items']):
                start_time = TimeUtils.smpte_to_seconds(item["start_time"])
                end_time = TimeUtils.smpte_to_seconds(item["end_time"])
                text = item['transcription']

                negative_time_check(start_time, end_time)
                item["end_time"] = time_cap_check(end_time, five_min_data)
                long_time_check(start_time, end_time, text)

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


def process_audio(request_id: str, data: BasePayload):
    """Main function to process audio for transcription and translation."""
    local_manager = LocalFileManager()

    # TODO client should be configured within retry block
    client = configure_genai(GEMINI_IDENTIFIER)

    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    # vocal_file_in_shared = "{}/splitter_data/{}_vocal.mp3".format(shared_dir, data.media_localization_metadata.video_id)
    # TODO add video_id, tell backend to fix
    vocal_file_in_shared = "{}/splitter_data/{}_vocal.mp3".format(shared_dir, data.media_localization_metadata.video_id)
    vocal_file_path = "llm_transcriber_data/{}_vocal.mp3".format(data.media_localization_metadata.video_id)

    local_manager.get_file(vocal_file_in_shared, vocal_file_path)

    voice_activity_detector_json_in_shared = "{}/voice_activity_detector_data/{}_voice_activity_detector.json".format(
        shared_dir, data.media_localization_metadata.video_id)
    voice_activity_detector_json_path = "llm_transcriber_data/{}_voice_activity_detector.json".format(
        data.media_localization_metadata.video_id)

    local_manager.get_file(voice_activity_detector_json_in_shared, voice_activity_detector_json_path)

    with open(voice_activity_detector_json_path, "r", encoding="utf-8") as file:
        json_data = json.load(file)

    collection = DubbingCaptions.from_json(json_data)

    # voice_activity_detector_json AND VOCAL.mp3 FILE DOWNLOADED
    # FOR EVERY 300 SECONDS CREATE A NEW JSON (don't cut dialogue midway)
    # SAVE OFFSET VARIABLE
    # CUT VOCAL FILE ACCORDING TO NEW JSON TIMESTAMPS
    # SUBTRACT OFFSET FROM TIMESTAMPS
    # CREATE AN OBJECT AND CALL GEMINI
    # PARSE STRING USING TRANSCRIBE AUDIO FROM
    # GET START END AND TRANSCRIPT
    # ADD OFFSET
    # COMBINE ALL JSONS/ SAVE INTO OLD JSON

    segment_dir = "llm_transcriber_data/{}_gemini_data".format(data.media_localization_metadata.video_id)
    os.makedirs(segment_dir, exist_ok=True)

    # FOR EVERY 300 SECONDS CREATE A NEW JSON
    offset = 0
    five_min_data_list = []
    responses = []
    failed_chunks = []
    total_prompt_tokens = 0
    total_thoughts_tokens = 0
    total_candidates_tokens = 0
    all_prompt_tokens_details = []
    cache_tokens_details = []
    for sent_id, sentence in collection.sentences.items():
        relative_sentence_end_time = sentence.end_time - offset

        if relative_sentence_end_time >= 180 or sent_id == len(collection.sentences):
            five_min_data = FiveMinData()

            # CUT VOCAL FILE ACCORDING TO NEW JSON TIMESTAMPS
            chunk_index = len(five_min_data_list)
            output_file = "{}/segment_{}.mp3".format(segment_dir, chunk_index)
            exact_chunk_duration = create_audio_segment(vocal_file_path, output_file, offset, sentence.end_time)

            five_min_data.start_time = offset
            five_min_data.end_time = offset + exact_chunk_duration
            five_min_data.offset = offset
            logger.debug("{} Five min offset value: {}".format(request_id, offset))

            if API_TYPE == ApiType.GEMINI_DEVELOPER:
                audio_data = upload_to_gemini(request_id, client, output_file)
            elif API_TYPE == ApiType.VERTEX:
                audio_data = process_audio_file(request_id, output_file)

            five_min_data.audio = audio_data

            # CREATE AN OBJECT
            five_min_data_list.append(five_min_data)

            offset += exact_chunk_duration

            five_min_data.relative_sentence_end_time = relative_sentence_end_time

            try:
                response, usage = get_transcription_from_gemini(request_id, audio_data, five_min_data, client, data)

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

                responses.append(response["items"])
            except Exception as e:
                logger.error("{} Failed to process chunk {} (time range {:.2f}s - {:.2f}s): {}".format(
                    request_id, chunk_index, five_min_data.start_time, five_min_data.end_time, e))
                logger.error(traceback.format_exc())
                failed_chunks.append({
                    "chunk_index": chunk_index,
                    "start_time": five_min_data.start_time,
                    "end_time": five_min_data.end_time,
                    "error": str(e)
                })
                responses.append([])  # Empty response for failed chunk, allows zip to work correctly

    logger.info("{} Gemini model used: {}".format(request_id, GEMINI_MODEL))
    logger.info("{} Transcription input prompt tokens: {}".format(request_id, total_prompt_tokens))
    logger.info("{} Transcription input prompt details: {}".format(request_id, all_prompt_tokens_details))
    logger.info("{} Transcription cache token details: {}".format(request_id, cache_tokens_details))
    logger.info("{} Transcription thought tokens: {}".format(request_id, total_thoughts_tokens))
    logger.info("{} Transcription output tokens: {}".format(request_id, total_candidates_tokens))

    # Log summary of failed chunks if any
    if failed_chunks:
        logger.warning("{} Processing completed with {} failed chunk(s) out of {} total chunks".format(
            request_id, len(failed_chunks), len(five_min_data_list)))

        # If ALL chunks failed, raise an error since there's no usable output
        if len(failed_chunks) == len(five_min_data_list):
            raise RuntimeError("{} All {} chunks failed to process. Cannot produce transcription output.".format(
                request_id, len(failed_chunks)))

    # Parse responses into structured data (skip empty responses from failed chunks)
    for single_segment_response, corresponding_five_min_data in zip(responses, five_min_data_list):
        if not single_segment_response:  # Skip empty responses from failed chunks
            logger.debug("{} Skipping empty response for chunk at time range {:.2f}s - {:.2f}s".format(
                request_id, corresponding_five_min_data.start_time, corresponding_five_min_data.end_time))
            continue
        parse_subtitle(request_id, single_segment_response, corresponding_five_min_data,
                       corresponding_five_min_data.start_time)

    # Save transcriptions
    final_json_path = populate_captions(request_id, five_min_data_list, data)

    # Get vocal file from shared storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    transcribed_json_path_in_shared = "{}/{}".format(shared_dir, final_json_path)

    local_manager.upload_file(final_json_path, transcribed_json_path_in_shared)

    # Clean up segment folder
    shutil.rmtree(segment_dir)
    os.remove(vocal_file_path)
    os.remove(final_json_path)

    logger.info(f"{request_id} llm transcription complete. temp dir cleaned up.")

    return final_json_path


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

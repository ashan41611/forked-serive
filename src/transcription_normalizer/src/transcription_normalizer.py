import argparse
import json
import logging.handlers
import math
import os
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from threading import Lock
from typing import Dict, List

from captions.captions import DubbingCaptions, Segment, Sentence
from sal.local_file_manager import LocalFileManager

from common.src.schemas import BasePayload, CompleteVideoProcessResponse, VideoMetadata
from transcription_normalizer.src.llm_shorter_gpt import split_dialogue_openai

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)


def normalize_transcriptions(broken_transcriptions: List[str], sentence: Sentence):
    segment_start_time = sentence.start_time

    input_segment_duration = sentence.get_duration()

    total_words = 0
    for transcription in broken_transcriptions:
        total_words = total_words + len(transcription.split())

    for transcription in broken_transcriptions:
        transcription_seg = Segment(text=transcription)

        ratio = len(transcription.split()) / total_words

        segment_duration = input_segment_duration * ratio

        transcription_seg.start_time = segment_start_time
        transcription_seg.end_time = segment_start_time + segment_duration

        segment_start_time = segment_start_time + segment_duration

        sentence.transcription.add_segment(transcription_seg)


def process_segment(request_id: str, segment: Segment, sentence: Sentence, char_limit: Dict, sentence_lock: Lock):
    chunk_count = math.ceil(len(segment.text) / char_limit)
    logger.debug("{} Working on shortening segment: {} of sentence: {}".format(
        request_id, segment.text, sentence.transcription._text))

    try:
        segment_hash = hash(segment)

        new_sentences, input_tokens, output_tokens = split_dialogue_openai(segment, chunk_count)

        logger.debug("{} these are output from llm: {}".format(request_id, new_sentences))

        # Lock only while modifying shared structure
        with sentence_lock:
            normalize_transcriptions(new_sentences, sentence)
            sentence.transcription.delete_segment_by_hash(segment_hash)

        return input_tokens, output_tokens

    except Exception as e:
        logger.critical("{} Failed to shorten segment {} of sentence {} because {}".format(
            request_id, segment.text, sentence.transcription._text, e))
        logger.critical(traceback.format_exc())

        return 0, 0


def transcription_divider(request_id: str, data: BasePayload) -> str:
    logger.info("{} Main called. Args passed".format(request_id))

    local_manager = LocalFileManager()

    # Get vocal file from shared storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    # Get json file from shared storage
    transcribed_json_path_in_shared = "{}/llm_transcriber_data/{}_llm_transcribed.json".format(
        shared_dir, data.media_localization_metadata.video_id)
    transcribed_json_path = "transcription_normalizer_data/{}_transcribed.json".format(
        data.media_localization_metadata.video_id)

    local_manager.get_file(transcribed_json_path_in_shared, transcribed_json_path)

    logger.debug("{} transcribed json downloaded into container".format(request_id))

    with open(transcribed_json_path, "r", encoding="utf-8") as file:
        json_data = json.load(file)

    collection = DubbingCaptions.from_json(json_data)
    char_limit = data.media_localization_metadata.character_limits.get(data.media_localization_metadata.source_language,
                                                                       50)

    sentence_locks = {sent_id: Lock() for sent_id in collection.sentences}

    tasks = []
    total_input_tokens = 0
    total_output_tokens = 0
    for sent_id, sentence in collection.sentences.items():
        for seg_id, segment in sentence.transcription.segments.items():
            if len(segment.text) > char_limit:
                tasks.append((sent_id, sentence, segment))

    max_workers = max(os.cpu_count() * 2, 1)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        task_handles: List[Future] = []
        for sent_id, sentence, segment in tasks:
            task_handle = executor.submit(process_segment, request_id, segment, sentence, char_limit,
                                          sentence_locks[sent_id])
            task_handles.append(task_handle)

        for task_handle in as_completed(task_handles):
            input_tokens, output_tokens = task_handle.result()
            total_input_tokens += input_tokens
            total_output_tokens += output_tokens

    logger.info("{} input tokens for normalizer: {}".format(request_id, total_input_tokens))
    logger.info("{} output tokens for normalizer: {}".format(request_id, total_output_tokens))

    output_dict = collection.to_json()

    # Upload transcription_normalized json file to shared storage
    transcribed_normalized_json_path = "transcription_normalizer_data/{}_transcribed.json".format(
        data.media_localization_metadata.video_id)
    with open(transcribed_normalized_json_path, "w") as json_file:
        json.dump(output_dict, json_file, ensure_ascii=False, indent=4)

    transcribed_normalized_json_path_in_shared = "{}/{}".format(shared_dir, transcribed_normalized_json_path)

    local_manager.upload_file(transcribed_normalized_json_path, transcribed_normalized_json_path_in_shared)

    response = CompleteVideoProcessResponse(**data.model_dump())
    sentences = []
    for sentence in collection.sentences.values():
        sentences.append(sentence.to_json())

    response.sentences = sentences

    return response, transcribed_normalized_json_path_in_shared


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

    transcription_divider(args.request_id, payload)

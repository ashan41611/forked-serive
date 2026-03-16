import argparse
import json
import logging.handlers
import math
import os
import traceback

import soundfile as sf
from captions.captions import DubbingCaptions, Segment, SegmentsInfo, WordInfo
from faster_whisper import WhisperModel
from sal.local_file_manager import LocalFileManager

from common.src.schemas import BasePayload, VideoMetadata
from transcriber.src import create_whole_text, llm_shorter

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)


def seconds_to_srt_time(seconds):
    # Convert seconds to hours, minutes, seconds, and milliseconds
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = seconds % 60
    only_seconds = int(seconds)
    milliseconds = int(seconds * 1000 - only_seconds * 1000)

    # Format the time string in SRT format
    return f"{hours:03}:{minutes:02}:{only_seconds:02},{milliseconds:03}"


def convert_to_srt_timestamp(start_seconds, end_seconds):
    start_time = seconds_to_srt_time(start_seconds)
    end_time = seconds_to_srt_time(end_seconds)
    return f"{start_time} --> {end_time}"


def generate_transcription(audio_file: str, source_language: str, collection: DubbingCaptions) -> DubbingCaptions:
    """
    Takes in paths of audio and its rttm
    For each segment, cut out a temp audio file, transcribe using whisper model
    Cutting audio prevents repetition as no repetition in very small segments
    Save transcription as an SRT
    start and duration from collection should be enough
    """
    model_path = "/root/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3"

    # TODO Run on GPU with FP16
    model = WhisperModel(model_path, device="cuda", compute_type="int8", local_files_only=True)

    # Open the audio file
    data, samplerate = sf.read(audio_file)

    # Iterate over segments in the RTTM file
    for sent_id, sentence in collection.sentences.items():

        start_sample = int(sentence.start_time * samplerate)
        end_sample = int(round((sentence.end_time), 3) * samplerate)

        # Extract audio segment
        audio_segment = data[start_sample:end_sample]

        temp_file_path = "temp_segment.wav"
        sf.write(temp_file_path, audio_segment, samplerate)

        parts, _ = model.transcribe(temp_file_path, task="transcribe", language=source_language, word_timestamps=True)

        # Write the transcribed text with label into the file
        part_count = 0
        all_part_duration = 0
        segment_info = SegmentsInfo()

        for i, part in enumerate(parts):

            part_count += 1

            start_time = float(round(sentence.start_time if part_count == 1 else sentence.start_time + part.start, 3))
            duration = float(round(part.end - part.start, 3))
            end_time = float(round((start_time + duration), 3))

            text = part.text if part.text and part.text.strip() else ("موسیقی" if source_language == "ur" else "Music")
            segment = Segment(text=text, start_time=start_time, end_time=end_time)
            segment.speaker_id = sentence.speaker_id

            for id, word in enumerate(part.words):
                word_inst = WordInfo()
                word_inst.word = word.word
                word_inst.probability = word.probability
                word_inst.start_time = word.start - all_part_duration
                word_inst.end_time = word.end - all_part_duration
                segment.word_details[id] = word_inst

            segment_info.add_segment(segment)

            all_part_duration += duration

        if part_count > 0:
            sentence.transcription = segment_info

            # words end few hundred millisecond before sentence end
            sentence.transcription._segments[-1].end_time = sentence.end_time

        # TODO to counter less than 0.3 empty dialogues from diarization, despite limit
        else:
            sentence_hash = hash(sentence)
            collection.delete_sentence_by_hash(sentence_hash)

    # Print a message indicating that the transcriptions with RTTM labels have been saved
    logger.info(f"Transcriptions saved in new_collection")
    return collection


def word_count_matcher(request_id: str, segment: Segment, new_sentences: list[str], seg_id: int, sent_id: int):
    original_word_count = len(segment.text.split())
    new_word_count = sum(len(s.split()) for s in new_sentences)

    if original_word_count == new_word_count:
        logger.info(
            "{} Word count verified after dividing segment:{} of sentence {}".format(request_id, seg_id, sent_id))
    else:
        logger.critical(
            "{} Word count mismatch after dividing segment:{} of sentence {}".format(request_id, seg_id, sent_id))


def second_divider(request_id: str, collection: DubbingCaptions) -> DubbingCaptions:
    for sent_id, sentence in collection.sentences.items():

        for seg_id, segment in sentence.transcription.segments.items():
            if len(segment.text) > 42:
                chunk_number = math.ceil(len(segment.text) / 35)
                logger.info(
                    "{} Working on shortening segment: {} of sentence: {}".format(request_id, seg_id, sent_id))

                total_words = 0
                try:
                    new_sentences = llm_shorter.breaker(segment, chunk_number)

                    # Check if word counts match
                    word_count_matcher(request_id, segment, new_sentences, seg_id, sent_id)

                    for new_sentence in new_sentences:
                        new_segment = Segment(text=new_sentence)
                        start_idx = total_words
                        end_idx = total_words + len(new_sentence.split()) - 1
                        new_segment.start_time = float(segment.word_details[start_idx].start_time + segment.start_time)
                        new_segment.end_time = float(segment.word_details[end_idx].end_time + segment.start_time)
                        new_segment.word_details = dict(list(segment.word_details.items())[start_idx:end_idx])

                        if new_segment.start_time == new_segment.end_time:
                            new_segment.start_time = new_segment.start_time - 1
                            logger.critical(
                                "{} same start, end time after second division in segment:{} of sentence{}".format(
                                    request_id, seg_id, sent_id))

                        total_words += len(new_sentence.split())

                        sentence.transcription.add_segment(new_segment)

                    segment_hash = hash(segment)
                    sentence.transcription.delete_segment_by_hash(segment_hash)

                except Exception as e:
                    logger.critical(
                        "{} Failed to shorten segment {} of sentence {} because {}".format(request_id, seg_id, sent_id,
                                                                                           e))
                    logger.critical(traceback.format_exc())

    return collection


def dialogue_transcriber(request_id: str, data: BasePayload):
    """
    Creates dialogue wise transcription

    This is the main function of script
    Runs when script initialized
    Takes in arguments
    Downloads:
    Rttm file
    Vocal file
    Generates Dialogue wise transcript srt file - called source (language) srt file
    Uploads source srt
    """

    logger.info("{} Main called. Args passed".format(request_id))

    local_manager = LocalFileManager()

    # Get vocal file from shared storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    vocal_file_path_in_shared = "{}/splitter_data/{}_vocal.wav".format(
        shared_dir, data.media_localization_metadata.video_id)
    vocal_file_path = "transcriber_data/{}_vocal.wav".format(data.media_localization_metadata.video_id)

    local_manager.get_file(vocal_file_path_in_shared, vocal_file_path)

    # Get vad json file from shared storage
    vad_json_path_in_shared = "{}/voice_activity_detector_data/{}_voice_activity_detector.json".format(
        shared_dir, data.media_localization_metadata.video_id)
    vad_json_path = "transcriber_data/{}_voice_activity_detector.json".format(
        data.media_localization_metadata.video_id)

    local_manager.get_file(vad_json_path_in_shared, vad_json_path)

    logger.debug("{} Vocals and vad json downloaded into container".format(request_id))

    with open(vad_json_path, "r", encoding="utf-8") as file:
        json_data = json.load(file)

    # getting transcription and 1st division
    collection = DubbingCaptions.from_json(json_data)

    logger.info("{} Dubbing captions populated using from json".format(request_id))

    logger.info("{} About to generate transcription".format(request_id))

    collection = generate_transcription(vocal_file_path, data.media_localization_metadata.source_language, collection)
    logger.info("{} Transcription generated".format(request_id))

    output_dict = collection.to_json()

    # Upload 1st break json file to shared storage
    first_break_json_path = "transcriber_data/{}_after_1st_breaking.json".format(
        data.media_localization_metadata.video_id)
    with open(first_break_json_path, "w") as json_file:
        json.dump(output_dict, json_file, ensure_ascii=False, indent=4)

    first_break_json_path_in_shared = "{}/{}".format(shared_dir, first_break_json_path)

    local_manager.upload_file(first_break_json_path, first_break_json_path_in_shared)

    # getting second division
    collection = second_divider(request_id, collection)

    output_dict = collection.to_json()

    # Upload transcribed json file to shared storage
    transcribed_json_path = "transcriber_data/{}_transcribed.json".format(data.media_localization_metadata.video_id)
    with open(transcribed_json_path, "w") as json_file:
        json.dump(output_dict, json_file, ensure_ascii=False, indent=4)

    transcribed_json_path_in_shared = "{}/{}".format(shared_dir, transcribed_json_path)

    local_manager.upload_file(transcribed_json_path, transcribed_json_path_in_shared)

    # removing files
    os.remove(vocal_file_path)
    os.remove("/workspace/temp_segment.wav")

    logger.info("{} Dialogue transcription done, function to whole transcribe about to start".format(request_id))

    whole_text_path = create_whole_text.whole_transcriber(request_id, data)

    return transcribed_json_path_in_shared, whole_text_path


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

    dialogue_transcriber(args.request_id, payload)

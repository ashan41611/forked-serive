import argparse
import json
import logging.handlers
import os
import shutil
from pathlib import Path

import demucs.separate
import ffmpeg
import numpy as np
import requests
import soundfile as sf
from sal.local_file_manager import LocalFileManager

from common.src.request_error_formatter import FormattedException
from common.src.schemas import BasePayload, VideoMetadata
from splitter.src.ffmpeg_functions import combine_chunks, get_video_chunk, convert_audio_to_low_bitrate_mp3

BACKEND_ADDRESS = os.path.expandvars(os.getenv("BACKEND_ADDRESS"))
LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)


def split_audio(request_id, input_file, video_id):
    """Splits the input audio file into equal chunks."""
    output_dir_for_chunks = "splitter_data/{}_chunks".format(video_id)
    if not os.path.exists(output_dir_for_chunks):
        os.makedirs(output_dir_for_chunks)

    # Probe the file to get metadata
    probe = ffmpeg.probe(input_file)

    # Extract duration if needed
    total_duration = float(probe['format']['duration'])

    logger.info("{} Duration found is: {}".format(request_id, total_duration))

    if total_duration < 600:  # If less than 10 minutes
        num_chunks = 1
    else:
        num_chunks = total_duration // 600  # Each chunk is 10 minutes (600 seconds)
        if total_duration % 600 > 0:
            num_chunks += 1  # Add an extra chunk if there's a remainder

    num_chunks = int(num_chunks)
    logger.info("{} Audio divided into {} parts".format(request_id, num_chunks))

    chunk_duration = round((total_duration / int(num_chunks)), 3)

    chunk_files = []
    for i in range(num_chunks):
        start_time = i * chunk_duration
        output_chunk = os.path.join(output_dir_for_chunks, f"chunk_{i + 1}.wav")
        chunk_files.append(output_chunk)

        get_video_chunk(input_file, start_time, chunk_duration, output_chunk)

        logger.debug("{} {} chunk created".format(request_id, i + 1))
    return chunk_files


def separate_audio_components(request_id, chunk_files, video_id):
    """Process each audio chunk with demucs"""

    output_dir_for_demucs = "splitter_data/{}_processed_chunks".format(video_id)
    if not os.path.exists(output_dir_for_demucs):
        os.makedirs(output_dir_for_demucs)

    logger.info("{} Directory for processed chunks created".format(request_id))

    # Run Demucs on each Chunk
    for chunk in chunk_files:
        logger.debug("{} working on {}".format(request_id, chunk))
        try:
            demucs.separate.main(
                ["--float32", "--two-stems", "vocals", "-n", "htdemucs", "--out", output_dir_for_demucs, chunk])
        except AssertionError as e:
            # Load the audio chunk to check if it's actually silent
            audio, samplerate = sf.read(chunk)
            if np.all(np.abs(audio) < 1e-6):  # Using a threshold to consider it silent
                logger.warning(f"{request_id} Chunk {chunk} is silent. Saving the chunk to specified locations.")

                # Define the output paths
                # chunk ='splitter_data/586589_processed_chunks/htdemucs/chunk_1.wav'
                chunk_path = Path(chunk)
                chunk_name = chunk_path.stem  # → 'chunk_1'
                output_dir = os.path.join(output_dir_for_demucs, "htdemucs", chunk_name)
                vocal_path = os.path.join(output_dir, "vocals.wav")
                non_vocal_path = os.path.join(output_dir, "no_vocals.wav")

                # Create the directory if it doesn't exist
                os.makedirs(output_dir, exist_ok=True)

                # Save the original chunk to both paths
                shutil.copyfile(chunk, vocal_path)
                shutil.copyfile(chunk, non_vocal_path)
            else:
                logger.error(f"{request_id} Assertion error occurred for non-silent chunk {chunk}: {e}")
                raise  # Re-raise the exception for non-silent chunks

        logger.info("{} Music vocal separated".format(request_id))


def combine_audio_files(request_id, video_id):
    """Combine the vocals and music into two single files."""
    logger.debug("{} Listing all chunks to concat".format(request_id))

    model_name = os.listdir("splitter_data/{}_processed_chunks".format(video_id))
    subfolder = os.path.join("splitter_data/{}_processed_chunks".format(video_id), model_name[0])
    sorted_chunk_files = sorted(os.listdir(subfolder), key=lambda x: int(x.split("_")[1]))

    with open("{}_vocals_file_paths.txt".format(video_id), "w") as vocal_file, open(
            "{}_non_vocals_file_paths.txt".format(video_id), "w") as non_vocals_file:
        for folder in sorted_chunk_files:
            chunk_folder = os.path.join(subfolder, folder)

            vocal_path = f"{chunk_folder}/vocals.wav"
            music_path = f"{chunk_folder}/no_vocals.wav"

            vocal_file.write(f"file '{vocal_path}'\n")

            non_vocals_file.write(f"file '{music_path}'\n")

    output_dir_to_save_vocal = "splitter_data/{}_vocal.wav".format(video_id)
    output_dir_to_save_music = "splitter_data/{}_music.wav".format(video_id)

    logger.info("{} Combining vocals".format(request_id))
    combine_chunks("{}_vocals_file_paths.txt".format(video_id), output_dir_to_save_vocal)

    logger.info("{} Combining music".format(request_id))
    combine_chunks("{}_non_vocals_file_paths.txt".format(video_id), output_dir_to_save_music)

    os.remove("{}_vocals_file_paths.txt".format(video_id))
    os.remove("{}_non_vocals_file_paths.txt".format(video_id))

    return output_dir_to_save_vocal, output_dir_to_save_music


def mv_splitter(request_id, data: BasePayload):
    logger.info("{} Separating music and vocals".format(request_id))

    local_manager = LocalFileManager()

    # Get Audio File From Shared Storage
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    audio_file_path_in_shared = "{}/splitter_data/{}_audio.wav".format(
        shared_dir, data.media_localization_metadata.video_id)
    audio_file_path = "splitter_data/{}_audio.wav".format(data.media_localization_metadata.video_id)

    local_manager.get_file(audio_file_path_in_shared, audio_file_path)

    logger.debug("{} Audio file downloaded into container".format(request_id))

    # Divide in chunks as model(demucs-ht) cant handle longer than 10 min
    chunks = split_audio(request_id, audio_file_path, data.media_localization_metadata.video_id)
    separate_audio_components(request_id, chunks, data.media_localization_metadata.video_id)

    # combine vocal chunks and music chunks
    local_vocal_path, local_music_path = combine_audio_files(request_id, data.media_localization_metadata.video_id)

    output_mp3 = "splitter_data/{}_vocal.mp3".format(data.media_localization_metadata.video_id)
    convert_audio_to_low_bitrate_mp3(local_vocal_path, output_mp3, num_of_channel=2)
    shared_vocal_mp3_path = "{}/{}".format(shared_dir, output_mp3)
    local_manager.upload_file(output_mp3, shared_vocal_mp3_path)
    logger.info("{} {}_vocal.mp3 created".format(request_id, data.media_localization_metadata.video_id))

    # with open(output_mp3, "rb") as mp3_file:
    #     # Create the files dictionary for the POST request
    #     files = {"audio": ("vocal.mp3", mp3_file, "audio/mp3")}

    #     url = f"{BACKEND_ADDRESS}/core/video/upload_audio_file/"

    #     # TODO: in multi part form data we need to send the json as string. is this the right way? find and fix
    #     data_to_send = {"media_localization_metadata": json.dumps(data.media_localization_metadata.model_dump())}

    #     # TODO: need to move this outside, and send mp3 path via request manager service update method to backend
    #     try:
    #         response = requests.post(url, files=files, data=data_to_send)
    #         logger.info("{} vocal.mp3 sent to Backend. Response: {}".format(request_id, response))

    #     except requests.exceptions.RequestException as e:
    #         formatted_exc = FormattedException(e)
    #         logger.error("{} Exception sending vocal.mp3 to Backend: {}".format(request_id, str(formatted_exc)))

    # Upload Output
    audio_mp3 = "splitter_data/{}_audio.mp3".format(data.media_localization_metadata.video_id)
    convert_audio_to_low_bitrate_mp3(audio_file_path, audio_mp3, num_of_channel=1)
    logger.info("{} mp3 audio created".format(request_id))
    shared_audio_mp3_path = "{}/{}".format(shared_dir, audio_mp3)
    local_manager.upload_file(audio_mp3, shared_audio_mp3_path)

    shared_vocal_path = "{}/{}".format(shared_dir, local_vocal_path)
    shared_music_path = "{}/{}".format(shared_dir, local_music_path)
    local_manager.upload_file(local_vocal_path, shared_vocal_path)
    # local_manager.upload_file(local_music_path, shared_music_path)

    logger.debug("{} Removing processed chunks folder".format(request_id))
    shutil.rmtree("splitter_data/{}_chunks".format(data.media_localization_metadata.video_id))
    shutil.rmtree("splitter_data/{}_processed_chunks".format(data.media_localization_metadata.video_id))
    os.remove(audio_file_path)  # {}_audio.wav
    os.remove(local_vocal_path)  # {}_vocal.wav
    os.remove(local_music_path)  # {}_music.wav
    os.remove(output_mp3)  # vocal.mp3
    # TODO is audio.wav used or audio.mp3? remove one.
    os.remove(audio_mp3)  # {}_audio.mp3

    return shared_vocal_path, shared_music_path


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

    mv_splitter(args.request_id, payload)

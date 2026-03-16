import argparse
import json
import os
import shutil

import librosa
import numpy as np
import soundfile as sf
from moviepy import AudioFileClip, CompositeAudioClip, VideoFileClip
from pydub import AudioSegment
from sal import LocalFileManager
from speech_dom.speech_dom import SpeechSegmentCollection

from common.src import service_connector


def total_duration(vocal_file_path):
    audio_data, sample_rate = sf.read(vocal_file_path)
    total_audio_length = len(audio_data) / sample_rate
    total_audio_length = round(total_audio_length, 3)
    return total_audio_length, sample_rate


def generate_silent_data(duration, sample_rate):
    # generates null amplitude digital signal
    num_samples = int(duration * sample_rate)
    silence = np.zeros(num_samples)
    return silence


def create_silence(id, duration, sample_rate, output_dir, extreme: bool = False):
    silence_data = generate_silent_data(duration, sample_rate)
    if extreme:
        silence_file_path = os.path.join(output_dir, f"silence_{id}.wav")

    else:
        silence_file_path = os.path.join(output_dir, f"silence_between_{id}_and_{id + 1}.wav")

    sf.write(silence_file_path, silence_data, sample_rate)


def creating_silent_segments(collection: SpeechSegmentCollection, total_length, sample_rate, output_dir):
    for id, dialogue in collection.speech_segments.items():
        # TODO add end time to speech segemnts
        # print(id)
        end_time_current = round((dialogue.start_time + dialogue.duration), 3)

        # need max end time as segments can overlap and next segment may even end before previous one ends!!
        if id == 1:
            end_time_max = end_time_current
        else:
            if end_time_max <= end_time_current:
                end_time_max = end_time_current
            elif end_time_max > end_time_current:
                end_time_max = end_time_max

        # start and end silence
        if id == 1 and dialogue.start_time != 0:
            duration = dialogue.start_time
            # print("the id is: ", id, "and duration is: ", duration)
            create_silence(id - 1, duration, sample_rate, output_dir, extreme=True)
        elif id == len(collection.speech_segments) and end_time_max < total_length:
            duration = round((total_length - end_time_max), 3)
            # print("the id is: ", id, "and duration is: ", duration)
            create_silence(id + 1, duration, sample_rate, output_dir, extreme=True)
            continue
        elif id == len(collection.speech_segments) and end_time_max >= total_length:
            continue

        # intermediate silences
        if end_time_max < collection.speech_segments[id + 1].start_time:
            duration = round((collection.speech_segments[id + 1].start_time - end_time_max), 3)
            # print("the id is: ", id, "and duration is: ", duration)
            create_silence(id, duration, sample_rate, output_dir)
            continue
        elif end_time_max >= collection.speech_segments[id + 1].start_time:
            continue


def time_stretch_audio(input_path, output_path, speed_factor):
    audio_time_series, sample_rate = librosa.load(input_path)  # Load the audio file
    y_stretched = librosa.effects.time_stretch(audio_time_series, rate=speed_factor)
    sf.write(output_path, y_stretched, sample_rate)


def adjusting_length_of_segments(collection, sample_rate, output_dir_length_changed, output_dir_as_is_translated):
    translated_data = {}

    for audio in os.listdir(output_dir_as_is_translated):
        id = audio.split("_")[1].split(".")[0]
        path = os.path.join(output_dir_as_is_translated, audio)
        length, _ = total_duration(path)
        translated_data[id] = {"length": length, "path": path}
        # print("id: ", id, "length: ", length, "path: ", path)

    for id, dialogue in collection.speech_segments.items():
        id = str(id)

        if id in translated_data:
            original_duration = dialogue.duration
            speed_factor = translated_data[id]["length"] / float(original_duration)
            # print("original duration: ", original_duration,
            #       "translated duration", translated_data[id]["length"],  speed_factor)
            output_path = os.path.join(output_dir_length_changed, f"segment_{id}_adjusted.wav")

            time_stretch_audio(translated_data[id]["path"], output_path, speed_factor)

        else:
            # print("Called id is: ", id)
            num_samples = int(dialogue.duration * sample_rate)

            silence = np.zeros(num_samples)

            silence_file_path = os.path.join(output_dir_length_changed, f"silent_segment_{id}_adjusted.wav")

            sf.write(silence_file_path, silence, sample_rate)


def volume_finder(path):
    # Load your audio file
    audio = AudioSegment.from_file(path)

    # Get the average loudness in dB
    loudness = audio.dBFS
    return audio, loudness


def adjusting_volume_of_segments(collection: SpeechSegmentCollection, sample_rate: int, output_dir_length_changed: str,
                                 output_dir_volume_changed: str, src_path: str):
    # get info of length changed audios
    generated_audio = {}
    for audio in os.listdir(output_dir_length_changed):
        path = os.path.join(output_dir_length_changed, audio)

        if "silent" in audio:
            shutil.copy(path, os.path.join(output_dir_volume_changed, audio))
        else:
            id = audio.split("_")[1]
            audio_data, volume = volume_finder(path)
            generated_audio[id] = {
                "volume": volume,
                "path": path,
                "audio_data": audio_data,
                "name": audio,
            }
            # print("id: ", id, "length: ", length, "path: ", path)

    # get info of source audios
    original_audio = {}
    for audio in os.listdir(src_path):
        id = audio.split("_")[1].split(".")[0]
        path = os.path.join(src_path, audio)
        audio_data, volume = volume_finder(path)
        original_audio[id] = {"volume": volume, "path": path, "audio_data": audio_data}
        # print("id: ", id, "length: ", length, "path: ", path)

    # adjust volume
    for id, dialogue in collection.speech_segments.items():
        id = str(id)
        if id in generated_audio:
            original_loudness = original_audio[id]["volume"]
            translated_loudness = generated_audio[id]["volume"]
            scale_factor = original_loudness - translated_loudness
            # print("original volume: ", original_loudness,
            #       "translated volume", generated_audio[id]["volume"],  scale_factor)
            new_translated_audio_data = generated_audio[id]["audio_data"] + scale_factor
            output_path = os.path.join(output_dir_volume_changed, generated_audio[id]["name"])
            new_translated_audio_data.export(output_path, format="wav")
            # sf.write(output_path, new_translated_audio_data, sample_rate)


def create_segment_dict(directory_path: str) -> dict:
    """creates a dict, id of each file key, name and path are values

    Arguments:
        directory_path -- _description_

    Returns:
        dict where eky is id and values are name and path
    """
    new_list = os.listdir(directory_path)
    arrange_dict = {}
    # fill in arrange_dict
    for file in new_list:
        id = file.split("_")[-2]
        arrange_dict[id] = {"name": file, "path": os.path.join(directory_path, file)}
    return arrange_dict


def overlap_audios(music_file_path: str, collection: SpeechSegmentCollection, video_id: str, code: str,
                   output_dir_length_changed: str, output_dir_overlap: str) -> str:
    """takes in music file and overlaps each voice segment one by one

    Arguments:
        music_file_path -- _description_
        collection -- _description_
        sample_rate -- _description_
        output_dir_length_changed -- _description_
        output_dir_overlap -- _description_
    """
    music_file = AudioFileClip(music_file_path)

    arranged_dict = create_segment_dict(output_dir_length_changed)

    dialogue_audio_list = [music_file]
    for id, dialogue in collection.speech_segments.items():
        delay = dialogue.start_time
        arranged_dict[str(id)]["clip"] = AudioFileClip(arranged_dict[str(id)]["path"]).with_start(delay)
        dialogue_audio_list.append(arranged_dict[str(id)]["clip"])

    # list_clips = [music_file, dialogue_audio_list]

    output = CompositeAudioClip(dialogue_audio_list)
    output_path = os.path.join(output_dir_overlap, f"{video_id}_{code}_dubbed.wav")
    output.write_audiofile(output_path)

    return output_path


def mux_audio_video(video_id: str, video_extension: str, lang_code: str, output_audio_path: str, silent_video_path: str,
                    output_dir_muxxed: str) -> str:
    """takes in silent video and an audio file and muxes them together

    Arguments:
        video_id -- _description_
        video_extension -- _description_
        lang_code -- _description_
        output_audio_path -- _description_
        silent_video_path -- _description_
        output_dir_muxxed -- _description_
    """
    video = VideoFileClip(silent_video_path)
    video = video.with_audio(AudioFileClip(output_audio_path))
    save_path = f"/workspace/store/{video_id}_{lang_code}_dubbed{video_extension}"
    # TODO add dynamic codec variable that changes according to video extension
    video.write_videofile(save_path, codec="libx264", audio_codec="aac")
    return save_path


def main():
    # Initialize the parser
    parser = argparse.ArgumentParser()

    # Add arguments
    parser.add_argument("--request_id", type=str, required=True)
    parser.add_argument("--organization_id", type=str, required=True, help="Path to the location")
    parser.add_argument("--project_id", type=str, required=True, help="ID of the uploaded video")
    parser.add_argument("--video_name", type=str, required=True, help="Path to the location")
    parser.add_argument("--video_id", type=str, required=True, help="ID of the uploaded video")
    parser.add_argument("--video_extension", type=str, required=True, help="Path to the location")
    parser.add_argument("--source_language", type=str, required=True, help="Path to the location")
    parser.add_argument("--target_languages", type=str, required=True, help="Path to the location")
    # Parse the arguments
    args = parser.parse_args()

    # Initialize local file manager
    manager = LocalFileManager("/workspace/store", "/workspace/mount")

    # Name of files to download
    collection_json = args.video_id + "_translated_json.json"
    vocal_file = args.video_id + "_vocal.wav"
    music_file = args.video_id + "_music.wav"
    silent_video = args.video_id + f"_silent{args.video_extension}"

    # Downlaod required files
    collection_json_path = manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                            args.video_extension, collection_json)
    vocal_file_path = manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                       args.video_extension, vocal_file)
    music_file_path = manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                       args.video_extension, music_file)
    silent_video_path = manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                         args.video_extension, silent_video)

    # Convert target languages string to list
    try:
        target_lang_list = args.target_languages.split(",")
    except:
        target_lang_list = [args.target_languages]

    # fetch broken translated audios
    translated_broken_audios = []
    for code in target_lang_list:
        broken_audio_dir = f"{args.video_id}_{code}_audios"
        dir = manager.get_folder(args.organization_id, args.project_id, args.video_name, args.video_name,
                                 args.video_extension, broken_audio_dir)
        translated_broken_audios.append(dir)

    # fetch source language audios
    src_folder = f"{args.video_id}_src_audios"
    src_path = manager.get_folder(args.organization_id, args.project_id, args.video_name, args.video_name,
                                  args.video_extension, src_folder)

    # create a populated speech segment collection instance from json
    with open(collection_json_path, "r", encoding="utf-8") as file:
        json_object = json.load(file)

    collection = SpeechSegmentCollection.from_json(json_object)

    # find total length of vocal file
    vocal_file_duration, sample_rate = total_duration(vocal_file_path)

    # First, create silence
    silence_dir_list = []
    for code in target_lang_list:
        output_dir_silence = f"/workspace/store/{args.video_id}_{code}_audios_silence"
        os.makedirs(output_dir_silence, exist_ok=True)
        silence_dir_list.append(output_dir_silence)
        creating_silent_segments(collection, vocal_file_duration, sample_rate, output_dir_silence)

    # change the length of broken audios to original segment duration
    # TODO add silence for not_translated
    length_changed_list = []
    for code in target_lang_list:
        output_dir_length_changed = (f"/workspace/store/{args.video_id}_{code}_audios_length_changed")

        os.makedirs(output_dir_length_changed, exist_ok=True)
        length_changed_list.append(output_dir_length_changed)

        output_dir_as_is_translated = f"/workspace/store/{args.video_id}_{code}_audios"
        adjusting_length_of_segments(collection, sample_rate, output_dir_length_changed, output_dir_as_is_translated)

    # change the volume of broken audios to original segment volume
    # TODO adjusting loudness, shortens audio, fixed by pydub but all audios just made loud, skip this for now
    volume_change_list = []
    for code in target_lang_list:
        output_dir_length_changed = (f"/workspace/store/{args.video_id}_{code}_audios_length_changed")
        output_dir_volume_changed = (f"/workspace/store/{args.video_id}_{code}_audios_volume_changed")

        os.makedirs(output_dir_volume_changed, exist_ok=True)
        volume_change_list.append(output_dir_volume_changed)
        adjusting_volume_of_segments(collection, sample_rate, output_dir_length_changed, output_dir_volume_changed,
                                     src_path)

    # composite audios to create dubbed audio
    save_dubbed_path = {}
    for code in target_lang_list:
        output_dir_length_changed = (f"/workspace/store/{args.video_id}_{code}_audios_length_changed")

        output_dir_overlap = f"/workspace/store/{args.video_id}_{code}_audios_overlap"
        os.makedirs(output_dir_overlap, exist_ok=True)
        output_audio_path = overlap_audios(music_file_path, collection, args.video_id, code, output_dir_length_changed,
                                           output_dir_overlap)

        save_dubbed_path[code] = output_audio_path

    # print(save_dubbed_path)

    # mux audio and video to create dubbed video
    muxxed_video_list = []
    for code in target_lang_list:
        output_dir_overlap = f"/workspace/store/{args.video_id}_{code}_audios_overlap"
        output_dir_muxxed = f"/workspace/store/{args.video_id}_{code}_muxxed"
        muxxed_path = mux_audio_video(args.video_id, args.video_extension, code, save_dubbed_path[code],
                                      silent_video_path, output_dir_muxxed)
        muxxed_video_list.append(muxxed_path)

    # # Upload the generated audio file to the server
    for code, path in save_dubbed_path.items():
        print(path)
        manager.upload_file(args.organization_id, args.project_id, args.video_id, args.video_name, args.video_extension,
                            path)

    # # Upload the generated audio file to the server
    for path in muxxed_video_list:
        manager.upload_file(args.organization_id, args.project_id, args.video_id, args.video_name, args.video_extension,
                            path)

    os.remove(music_file_path)
    os.remove(silent_video_path)
    os.remove(collection_json_path)
    os.remove(vocal_file_path)

    shutil.rmtree(src_path)
    for broken_translated_dir in translated_broken_audios:
        shutil.rmtree(broken_translated_dir)

    for silence_dir in silence_dir_list:
        shutil.rmtree(silence_dir)

    for length_dir in length_changed_list:
        shutil.rmtree(length_dir)

    for volume_dir in volume_change_list:
        shutil.rmtree(volume_dir)

    for code in target_lang_list:
        output_dir_overlap = f"/workspace/store/{args.video_id}_{code}_audios_overlap"
        shutil.rmtree(output_dir_overlap)

    # Send back progress report
    service_connector.send_service_update(args.request_id, data, {})


if __name__ == "__main__":
    main()

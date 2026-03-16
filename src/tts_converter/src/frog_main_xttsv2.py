import argparse
import json
import os
import subprocess

from TTS.api import TTS
from sal import LocalFileManager
from speech_dom.speech_dom import SpeechSegmentCollection

from common.src import service_connector


def cut_vocal_file(request_id: str, vocal_file: str, collection: SpeechSegmentCollection, output_dir: str):
    """
    Cut and save vocal file segments for each speech segment in the collection.

    :param vocal_file: Path to the input vocal file.
    :param collection: A collection of SpeechSegment objects.
    :param output_dir: Directory to save the extracted segments.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for i, segment in collection.speech_segments.items():
        start_time = segment.start_time
        end_time = round((start_time + segment.duration), 3)
        output_file = os.path.join(output_dir, f"segment_{segment.id}.wav")

        extract_cmd = ["ffmpeg", "-y", "-loglevel", "panic", "-i", vocal_file, "-ss", str(start_time), "-to",
                       str(end_time), "-c", "copy", output_file]
        result = subprocess.run(extract_cmd, check=True)

        if result.returncode != 0:
            additional_data = {"return_code": result.returncode}
            service_connector.send_service_update(request_id, data, additional_data,
                                                  Exception("Unknown error splitting vocals"))

    print("Vocals split successfully")


def group_vocals_for_each_speaker(output_dir: str, collection: SpeechSegmentCollection):
    """
    Groups vocal files by speaker and concatenates them into a single file for each speaker.

    :param output_dir: Directory containing the individual vocal segments.
    :param collection: A collection of SpeechSegment objects.
    """
    vocal_files = os.listdir(output_dir)

    temp_lists = []

    for _, segment in collection.speech_segments.items():
        temp_list_path = os.path.join(output_dir, f"speaker_{segment.speaker_id}_list.txt")

        if temp_list_path not in temp_lists:
            temp_lists.append(temp_list_path)

        # Create a temporary list file for FFmpeg
        with open(temp_list_path, "a") as temp_list_file:
            for vocal_file in vocal_files:
                if f"_{segment.id}." in vocal_file:
                    temp_list_file.write(f"file {os.path.join(output_dir, vocal_file)}\n")

    return temp_lists


def concat_vocals_for_each_speaker(request_id: str, output_dir: str, temp_lists: list) -> dict[str, str]:
    concat_files = {}
    for list in temp_lists:
        speaker_id = list.split("_")[-2]
        concat_file = os.path.join(output_dir, f"{speaker_id}.wav")
        concat_files[speaker_id] = concat_file
        # Concatenate files using FFmpeg
        concat_cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", list, "-c", "copy",
                      concat_file]
        result = subprocess.run(concat_cmd, check=True)

        if result.returncode != 0:
            additional_data = {"return_code": result.returncode}
            service_connector.send_service_update(request_id, data, additional_data,
                                                  Exception("Unknown error concating vocals"))

    print("Vocals concatenated successfully.")
    return concat_files


def create_tts(model, dubbing_captions: SpeechSegmentCollection, concat_files: dict[str, str],
               output_dir_translated: str, code: str):
    for _, speech_segment in dubbing_captions.speech_segments.items():
        output_file_path = os.path.join(output_dir_translated, f"segment_{speech_segment.id}.wav")

        specific_segement_being_cloned = f"/workspace/store/{dubbing_captions.video_id}_src_audios/segment_{speech_segment.id}.wav"

        if code in speech_segment.translation and speech_segment.translation[code].get("text") != "not translated":
            model.tts_to_file(
                text=speech_segment.translation[code]["text"],
                file_path=output_file_path,
                speaker_wav=[concat_files[str(speech_segment.speaker_id)]]
                            + [specific_segement_being_cloned] * 3,
                language=code,
                speed=2.0,
                # TODO also can take emotions  send in emotions
                # higher speed slow, lower speed makes fast
                # 0 to 2 possible values
                # re-check from code above values
                # TODO going to adjust speed in av_synchronizer container, but could do here also
                # speed=2
                # # dont un-comment as after faster whisper even longer dialogues cut into smaller pieces so no need
                # # for long sentences , uncomment following code line:
                # split_sentences=True,
            )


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

    # Convert target languages string to list
    try:
        target_lang_list = args.target_languages.split(",")
    except:
        target_lang_list = [args.target_languages]

    # write names of files to download
    vocal_file = args.video_id + "_vocal.wav"
    collection_json = args.video_id + "_translated_json.json"

    # initialize local file manager
    manager = LocalFileManager("/workspace/store", "/workspace/mount")

    # download required files
    collection_json_path = manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                            args.video_extension, collection_json, "")

    vocal_file_path = manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                       args.video_extension, vocal_file, "")

    # create a populated speech segment collection instance from json
    with open(collection_json_path, "r", encoding="utf-8") as file:
        json_object = json.load(file)

    dubbing_captions = SpeechSegmentCollection.from_json(json_object)

    # call model
    # model search in terminal: tts --list_models
    model = TTS("tts_models/multilingual/multi-dataset/xtts_v2", gpu=True)

    # Output directory for saving audio files
    output_dir_src = f"/workspace/store/{args.video_id}_src_audios"
    os.makedirs(output_dir_src, exist_ok=True)

    # create segments of spoken dialogue
    cut_vocal_file(args.request_id, vocal_file_path, dubbing_captions, output_dir_src)

    # group vocals for each speaker
    list_of_lists = group_vocals_for_each_speaker(output_dir_src, dubbing_captions)

    # concat vocals for each speaker
    concat_files = concat_vocals_for_each_speaker(args.request_id, output_dir_src, list_of_lists)

    # clone voice and carryout TTS
    for code in target_lang_list:
        output_dir_translated = f"/workspace/store/{args.video_id}_{code}_audios"

        if not os.path.exists(output_dir_translated):
            os.makedirs(output_dir_translated)

        create_tts(model, dubbing_captions, concat_files, output_dir_translated, code)

        # upload_files_in_directory(UPLOAD_URL, output_dir)
        manager.upload_folder(args.organization_id, args.project_id, args.video_name, output_dir_translated)

    for _, concat_file_path in concat_files.items():
        os.remove(concat_file_path)

    for list_path in list_of_lists:
        os.remove(list_path)

    # upload_files_in_directory(UPLOAD_URL, output_dir)
    manager.upload_folder(args.organization_id, args.project_id, args.video_name, output_dir_src)

    os.remove(vocal_file_path)
    os.remove(collection_json_path)

    # Send back progress report
    service_connector.send_service_update(args.request_id, data, {})


if __name__ == "__main__":
    main()

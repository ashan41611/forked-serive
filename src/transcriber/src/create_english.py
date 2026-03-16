import argparse
import json
import os

import soundfile as sf
from faster_whisper import WhisperModel
from sal import LocalFileManager
from speech_dom.speech_dom import SpeechSegmentCollection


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


def generate_transcription_with_rttm(audio_file, source_language: str, collection: SpeechSegmentCollection):
    """
    Takes in paths of audio and its rttm
    Using pyannote annotation to parse rttm
    Get segments, track(will call it label, unique id for each dialogue) and label(will call it speaker id - why this confusing naming scheme???)
    For each segment, cut out a temp audio file, transcribe using whisper model
    Cutting audio prevents repetition as no repetition in very small segments
    Save transcription as an SRT
    pyannote annotation used to visualize multiple speakers and parse rttm but as not using that so:
    start and duration from collection should be enough
    """
    # Load the model
    model_size = "large-v3"

    # Run on GPU with FP16
    model = WhisperModel(model_size, device="cuda", compute_type="int8")

    # Open the audio file
    data, samplerate = sf.read(audio_file)

    lang = source_language
    new_count = 1
    initial_prompt = []

    # Iterate over segments in the RTTM file
    for id, dialogue in collection.speech_segments.items():

        # TODO get word level confidence and put in dubbing captions class
        start_sample = int(dialogue.start_time * samplerate)
        end_sample = int(round((dialogue.duration + dialogue.start_time), 3) * samplerate)

        # Extract audio segment
        audio_segment = data[start_sample:end_sample]

        temp_file_path = "temp_segment.wav"
        sf.write(temp_file_path, audio_segment, samplerate)

        # Transcribe the audio segment
        if len(initial_prompt) < 10:
            send_prompt = " ".join(initial_prompt)
        else:
            send_prompt = " ".join(initial_prompt[-10:])

        parts, info = model.transcribe(temp_file_path, task="translate", language=lang, beam_size=5, patience=1,
                                       word_timestamps=True, initial_prompt=send_prompt)

        # Write the transcribed text with label into the file
        for i, part in enumerate(parts):
            # Check if the part has valid text

            list_to_avoid = ["Music", "[Music]", "موسیقی", "[موسیقی]", "موسیقا", "[موسیقا]"]

            if part.text and part.text.strip() and part.text not in list_to_avoid:
                collection.speech_segments[new_count].any_to_english = part.text

                initial_prompt.append(part.text)
            else:
                continue  # Skip empty non-vocal parts

    # Print a message indicating that the transcriptions with RTTM labels have been saved
    print(f"Transcriptions saved in collection")
    return collection


def main():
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
    # Initialize the parser
    parser = argparse.ArgumentParser()

    # Add arguments
    parser.add_argument("--organization_id", type=str, required=True, help="Path to the location")
    parser.add_argument("--project_id", type=str, required=True, help="ID of the uploaded video")
    parser.add_argument("--video_name", type=str, required=True, help="Path to the location")
    parser.add_argument("--video_id", type=str, required=True, help="ID of the uploaded video")
    parser.add_argument("--video_extension", type=str, required=True, help="Path to the location")
    parser.add_argument("--source_language", type=str, required=True, help="Path to the location")
    parser.add_argument("--target_languages", type=str, required=True, help="Path to the location")

    # Parse the arguments
    args = parser.parse_args()

    local_manager = LocalFileManager("/workspace/store", "/workspace/mount")

    # Get vocal file from shared storage
    vocal_file = args.video_id + "_vocal.wav"
    vocal_file_path = local_manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                             args.video_extension, vocal_file)

    # Get transcribed json file from shared storage
    json_file = args.video_id + "_transcribed.json"
    json_file_path = local_manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                            args.video_extension, json_file)

    with open(json_file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    collection = SpeechSegmentCollection.from_json(data)

    # Generate dialogue wise transcription
    collection = generate_transcription_with_rttm(vocal_file_path, args.source_language, collection)

    transcription_file_path = f"/workspace/store/{args.video_id}_AnyToEnglish.srt"
    collection.create_transcription_srt(transcription_file_path)

    output_dict = collection.to_json()

    local_manager.upload_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                              args.video_extension, transcription_file_path)
    os.remove(vocal_file_path)
    os.remove("/workspace/temp_segment.wav")

    # Specify the path where you want to save the file
    file_path = os.path.join("/workspace/mount", args.organization_id, args.project_id, args.video_name, "stage_3",
                             f"{args.video_id}_transcribed.json")
    # Write JSON data to the file
    with open(file_path, "w") as json_file:
        json.dump(output_dict, json_file, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()

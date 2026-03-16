import json
import os

import soundfile as sf
from captions.captions import DubbingCaptions, Translation
from faster_whisper import WhisperModel
from sal import LocalFileManager


def generate_any_to_english(audio_file, source_language: str, collection: DubbingCaptions) -> DubbingCaptions:
    """
    Takes in path of audio
    For each segment, cut out a temp audio file, translate using whisper model
    save translation for each dialogue into collection
    """
    model_path = "/root/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3"
    collection.translation_languages.append("whisper-en")

    # Run on GPU with FP16
    model = WhisperModel(model_path, device="cuda", compute_type="int8", local_files_only=True)

    # Open the audio file
    data, samplerate = sf.read(audio_file)

    lang = source_language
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

        parts, _ = model.transcribe(temp_file_path, task="translate", language=lang, beam_size=5, patience=1,
                                    word_timestamps=True, initial_prompt=send_prompt)

        # Write the transcribed text with label into the file
        for i, part in enumerate(parts):
            # Check if the part has valid text

            list_to_avoid = ["Music", "[Music]", "موسیقی", "[موسیقی]", "موسیقا", "[موسیقا]"]

            if part.text and part.text.strip():

                segment = collection.get_dialogue_by_id(id)

                translation = Translation(translated_text=part.text)

                segment.translation["whisper-en"] = translation

                if part.text in list_to_avoid:
                    segment.translation["whisper-en"] = (part.text)  # could also do 'not transcribed'
                    continue

                initial_prompt.append(part.text)

            else:
                continue  # Skip empty non-vocal parts

    # Print a message indicating that the transcriptions with RTTM labels have been saved
    print(f"Any-to-English done")
    return collection


def pseudo_main(organization_id: str, project_id: str, video_name: str, video_id: str, video_extension: str,
                source_language: str, target_languages: str):
    """
    Creates any to english translation for every dialogue

    This is the main function of script
    Runs when script initialized
    Takes in arguments
    Downloads:
    transcribed json
    Vocal file
    Generates Dialogue wise any to english translation
    Updates transcribed json
    """
    local_manager = LocalFileManager("/workspace/store", "/workspace/mount")

    # Get vocal file from shared storage
    vocal_file = video_id + "_vocal.wav"
    vocal_file_path = local_manager.get_file(organization_id, project_id, video_id, video_name, video_extension,
                                             vocal_file)

    # saving response in a json
    # Get vocal file from shared storage
    json_file = video_id + "_transcribed.json"
    json_file_path = local_manager.get_file(organization_id, project_id, video_id, video_name, video_extension,
                                            json_file)
    with open(json_file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    collection = DubbingCaptions.from_json(data)

    # Generate dialogue wise transcription
    collection_modified = generate_any_to_english(vocal_file_path, source_language, collection)

    output_dict = collection_modified.to_json()

    os.remove(vocal_file_path)
    os.remove("/workspace/temp_segment.wav")

    # Specify the path where you want to save the file
    file_path = os.path.join("/workspace/mount", organization_id, project_id, video_name, "stage_3",
                             f"{video_id}_transcribed.json")

    # Write JSON data to the file
    with open(file_path, "w") as json_file:
        json.dump(output_dict, json_file, ensure_ascii=False, indent=4)

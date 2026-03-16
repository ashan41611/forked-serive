import subprocess

import openai


##############################################################################
# 1. Helper Functions
##############################################################################


def capture_video_frame(video_path, timestamp, output_image):
    """
    Uses ffmpeg to capture a single frame from `video_path` at `timestamp` seconds
    and saves it to `output_image`.
    """
    # Example ffmpeg command:
    #   ffmpeg -ss 12.5 -i my_video.mp4 -frames:v 1 frame.jpg
    #
    # Explanation:
    #   -ss 12.5       => seek to 12.5 seconds in the video
    #   -i my_video.mp4 => input file
    #   -frames:v 1    => capture exactly one frame
    #   frame.jpg      => output image
    #
    # check=True raises an exception if the process fails.

    timestamp_str = str(timestamp)
    ffmpeg_cmd = ["ffmpeg", "-y", "-ss", timestamp_str, "-i", video_path, "-frames:v", "1", output_image]
    subprocess.run(ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def get_midpoint(start_time, end_time):
    """
    Return the midpoint (in seconds) between start_time and end_time.
    Used to pick a frame from somewhere in the middle of the dialogue segment.
    """
    return (start_time + end_time) / 2.0


##############################################################################
# 2. Main Function to Generate Dialogue Contexts
##############################################################################


def generate_dialogue_contexts(json_data, video_path):
    """
    For each speech segment in the structured JSON:
      1. Extract or reference an image from the relevant time range in the video.
      2. Call an LLM to create a context/summary for that dialogue.
    Returns a list of dictionaries, each containing:
      - segment_index
      - time_range
      - transcription
      - image_path
      - llm_response (the summary or context text from the LLM)
    """
    # If using OpenAI, ensure your API key is set:
    # openai.api_key = os.getenv("OPENAI_API_KEY")  # or set it directly (not recommended)

    speech_segments = json_data["speech_segments"]
    dialogue_contexts = []

    for idx, segment in enumerate(speech_segments):
        start_time = segment["start_time"]
        end_time = segment["end_time"]
        transcription = segment.get("transcription", "")
        speaker_id = segment.get("speaker_id", -1)

        # 2.1. Capture an image from the middle of the dialogue segment
        # If start_time == end_time or end_time < start_time, handle edge cases
        midpoint = get_midpoint(start_time, end_time)

        # Build a unique filename for this segment
        output_image_path = f"dialogue_segment_{idx}.jpg"

        try:
            capture_video_frame(video_path, midpoint, output_image_path)
        except subprocess.CalledProcessError:
            # If ffmpeg fails, handle the error or log it
            output_image_path = None

        # 2.2. Construct a prompt for the LLM
        prompt = (
            "You are a helpful assistant for correcting or summarizing video dialogues.\n\n"
            f"**Speaker ID**: {speaker_id}\n"
            f"**Dialogue Time Range**: {start_time:.2f}s to {end_time:.2f}s\n"
            f"**Transcription**: {transcription}\n\n"
            "Please create a short contextual summary or any relevant correction:\n"
        )

        # 2.3. Call the LLM with the constructed prompt
        # (Note: We use text-davinci-003 as an example. Adjust for your model.)
        try:
            response = openai.Completion.create(model="text-davinci-003", prompt=prompt, max_tokens=80, temperature=0.3)
            llm_text = response["choices"][0]["text"].strip()
        except Exception as e:
            # If the API call fails, store the error or handle appropriately
            llm_text = f"Error calling LLM: {e}"

        # 2.4. Store results in a dictionary
        dialogue_contexts.append(
            {
                "segment_index": idx,
                "time_range": f"{start_time:.2f} - {end_time:.2f}",
                "speaker_id": speaker_id,
                "transcription": transcription,
                "image_path": output_image_path,
                "llm_response": llm_text,
            }
        )

    return dialogue_contexts


##############################################################################
# 3. Example Usage
##############################################################################

if __name__ == "__main__":
    # Replace 'my_video.mp4' with your actual video file path
    video_file_path = "my_video.mp4"

    # Example JSON data (replace with your actual data)
    json_data = {
        "media_localization_metadata": {
            "organization_id": "2",
            "translation_languages": ["en", "whisper-en"],
            "segment_count": 23,
            "project_id": "7",
            "video_id": "7",
            "video_name": "testing_full_pipeline_shortest",
        },
        "speech_segments": [
            {
                "start_time": 0.655,
                "end_time": 1.026,
                "speaker_id": 2,
                "transcription": " ایک منٹ",
            },
            {
                "start_time": 1.263,
                "end_time": 2.394,
                "speaker_id": 2,
                "transcription": " میں ذرا چیک کرتی ہوں",
            },
            # ... etc. more segments ...
        ],
    }

    # Generate contexts
    all_contexts = generate_dialogue_contexts(json_data, video_file_path)

    # Print or save the results
    for ctx in all_contexts:
        print("Segment Index:", ctx["segment_index"])
        print("Time Range:", ctx["time_range"])
        print("Speaker ID:", ctx["speaker_id"])
        print("Transcription:", ctx["transcription"])
        print("Captured Image:", ctx["image_path"])
        print("LLM Response:", ctx["llm_response"])
        print("-" * 60)

import argparse
import subprocess

from faster_whisper import WhisperModel
from pydub import AudioSegment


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

    # Get video and cut out desired audio

    input_file = "/workspace/500.mp4"
    start_time = "00:06:05"
    duration = "00:00:30"
    output_file = "output_audio.wav"

    command = ["ffmpeg", "-i", input_file, "-ss", start_time, "-t", duration, "-vn", "-acodec", "pcm_s16le", "-y",
               output_file]

    subprocess.run(command)

    # Slow down by reducing the playback speed (e.g., 0.8x slower)

    audio = AudioSegment.from_file(output_file)

    slowed_audio = audio._spawn(audio.raw_data, overrides={"frame_rate": int(audio.frame_rate * 0.8)}).set_frame_rate(
        audio.frame_rate)

    slowed_audio.export("slowed_audio.wav", format="wav")

    # Transcribe slowed audio
    model_size = "large-v3"
    model = WhisperModel(model_size, device="cuda", compute_type="int8")

    segments, info = model.transcribe("slowed_audio.wav", language="ur", beam_size=5)

    # print(info)
    # print(len(segments))

    for segment in segments:
        print("first")

    for segment in segments:
        print("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, segment.text))

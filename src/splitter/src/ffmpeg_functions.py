import ffmpeg


def get_audio_from_video(input_path: str, output_path: str):
    ffmpeg.input(input_path).output(
        output_path,
        vn=None,  # Disable video
        acodec='libmp3lame',  # Use MP3 encoder
        **{'qscale:a': 4}  # quality scale (1= cd level, 9= bad, llm can handle such quality)
    ).global_args('-loglevel', 'error').run(overwrite_output=True, capture_stderr=True)


def get_mute_video(input_path: str, output_path: str):
    ffmpeg.input(input_path).output(
        output_path,
        an=None,
        vcodec='copy'
    ).global_args('-loglevel', 'error').run(overwrite_output=True, capture_stderr=True)


def get_video_chunk(input_file: str, start_time: float, chunk_duration: float, output_chunk: str):
    ffmpeg.input(input_file, ss=start_time, t=chunk_duration).output(
        output_chunk
    ).global_args('-loglevel', 'error').run(overwrite_output=True, capture_stderr=True)


def combine_chunks(input_file: str, output_dir: str):
    ffmpeg.input(input_file, f='concat', safe=0).output(
        output_dir, c='copy'
    ).global_args('-loglevel', 'error').run(overwrite_output=True, capture_stderr=True)


def convert_audio_to_low_bitrate_mp3(output_dir_vocal: str, output_mp3: str, num_of_channel: int):
    ffmpeg.input(output_dir_vocal).output(
        output_mp3,
        ac=num_of_channel,
        audio_bitrate="32k",
        y=None
    ).global_args('-loglevel', 'error').run(overwrite_output=True, capture_stderr=True)

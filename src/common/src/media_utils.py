import ffmpeg


class VideoUtils:
    @staticmethod
    def get_video_fps(input_file):
        # Probe the file to get metadata
        probe = ffmpeg.probe(input_file)

        # Find the first video stream
        video_stream = next((stream for stream in probe['streams'] if stream['codec_type'] == 'video'), None)

        if video_stream is None:
            raise ValueError("No video stream found")

        # FPS is often stored as a string like "25/1" or "30000/1001"
        r_frame_rate = video_stream.get('r_frame_rate', '0/0')
        num, denom = map(int, r_frame_rate.split('/'))
        fps = num / denom if denom != 0 else 0

        return fps

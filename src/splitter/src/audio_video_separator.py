import argparse
import logging.handlers
import os
from pathlib import Path
from urllib.parse import urlparse

from sal.local_file_manager import LocalFileManager
from sal.s3_file_manager import S3FileManager

from common.src.schemas import BasePayload, VideoMetadata
from splitter.src.ffmpeg_functions import get_audio_from_video, get_mute_video

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)


def separate_audio_video(request_id: str, input_video_path, data: BasePayload):
    """
    Takes in input video path and desired output path
    Uses ffmpeg
    Creates silent video(at output path) and keeps original format
    Creates audio only(at output path), re-encodes audio to wav file (with re-encoding audio gets messed up)
    """
    # Extract audio from video and convert to wav file
    file_extension = Path(data.media_localization_metadata.video_path).suffix
    mute_video_path = "splitter_data/{}_mute{}".format(data.media_localization_metadata.video_id, file_extension)
    audio_path = "splitter_data/{}_audio.wav".format(data.media_localization_metadata.video_id)

    logger.info("{} Extracting audio from video".format(request_id))

    # Extract audio and convert to mp3 file
    get_audio_from_video(input_video_path, audio_path)

    # Remove audio from video and copy video stream with re-encoding to mp4
    logger.info("{} Extracting muted video from video".format(request_id))

    # Extract mute video
    # get_mute_video(input_video_path, mute_video_path)

    return mute_video_path, audio_path


def av_splitter(request_id: str, data: BasePayload):
    """
    'Divides a video into silent video and audio only files'

    This is the main function of script
    When script initialized, it takes in arguments
    Downloads the video, creates output paths and divides video into two components: video only, audio only
    Uploads created files
    """
    logger.debug("{} Main called, args parsed".format(request_id))

    file_manager = LocalFileManager()

    # Get Uploaded Video File From Shared Storage
    local_video_path = "splitter_data/{}{}".format(data.media_localization_metadata.video_id,
                                                   Path(data.media_localization_metadata.video_path).suffix)

    def parse_s3_url(s3_url):
        parsed = urlparse(s3_url)
        if parsed.scheme != "s3":
            raise ValueError("URL must start with s3://")
        bucket = parsed.netloc
        key = parsed.path.lstrip('/')
        return bucket, key

    if data.media_localization_metadata.video_path.startswith("s3://"):
        bucket, object = parse_s3_url(data.media_localization_metadata.video_path)
        access_key = os.getenv("AWS_ACCESS_KEY_ID")
        secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        region = "us-east-1"
        s3_file_manager = S3FileManager(bucket, access_key, secret_key, region)
        s3_file_manager.get_file(object, local_video_path)
    else:
        file_manager.get_file(data.media_localization_metadata.video_path, local_video_path)

    logger.debug("{} Full video downloaded into container".format(request_id))

    # Generate Output
    local_mute_video_path, local_audio_path = separate_audio_video(request_id, local_video_path, data)

    logger.info("{} Audio and mute video separated".format(request_id))

    # Upload Output
    shared_dir = "/workspace/shared/{}".format(data.shared_dir_path())

    shared_mute_video_path = "{}/{}".format(shared_dir, local_mute_video_path)
    shared_audio_path = "{}/{}".format(shared_dir, local_audio_path)

    # file_manager.upload_file(local_video_path, "{}/web".format(shared_dir))
    # file_manager.upload_file(local_mute_video_path, shared_mute_video_path)
    file_manager.upload_file(local_audio_path, shared_audio_path)

    logger.info("{} Mute video and audio uploaded".format(request_id))

    os.remove(local_video_path)  # {}.{} remove local video
    # os.remove(local_mute_video_path)  # {}_mute.{}  remove local mute video
    os.remove(local_audio_path)  # {}_audio.wav remove local audio.wav

    return local_mute_video_path, local_audio_path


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

    av_splitter(args.request_id, payload)

import argparse
import os
import shutil
import subprocess

import cv2
from sal import LocalFileManager
from tqdm import tqdm

from common.src import service_connector


def create_upscaled_lipsynced_video(audio: str, video: str, video_id: str, target_lang_code: str, video_extension: str):
    # Paths
    inputVideoPath = video
    outputPath = "/workspace/store"
    unProcessedFramesFolderPath = os.path.join(outputPath, "frames")
    gfpganFolderName = "/workspace/GFPGAN"
    outputVideoPath = (f"/workspace/store/{video_id}_{target_lang_code}_partial{video_extension}")

    # Create output directory for frames if not exists
    if not os.path.exists(unProcessedFramesFolderPath):
        os.makedirs(unProcessedFramesFolderPath)

    # Step 1: Extract frames from the input video
    vidcap = cv2.VideoCapture(inputVideoPath)
    numberOfFrames = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = vidcap.get(cv2.CAP_PROP_FPS)

    for frameNumber in tqdm(range(numberOfFrames)):
        _, image = vidcap.read()
        if image is not None:
            cv2.imwrite(os.path.join(unProcessedFramesFolderPath, f"{frameNumber:04d}.jpg"), image)

    # Step 2: Upscale each frame using GFPGAN
    inference_command = ["python3", "/workspace/GFPGAN/inference_gfpgan.py", "-i", unProcessedFramesFolderPath, "-o",
                         outputPath, "-v", "1.3", "-s", "1", "--bg_upsampler", "None"]
    subprocess.run(inference_command, cwd=gfpganFolderName, check=True)

    # Step 3: Reconstruct the upscaled frames into a video
    restoredFramesPath = os.path.join(outputPath, "restored_imgs")
    outputVideoWriter = None

    for filename in tqdm(sorted(os.listdir(restoredFramesPath))):
        img = cv2.imread(os.path.join(restoredFramesPath, filename))
        if outputVideoWriter is None:
            height, width, layers = img.shape
            size = (width, height)
            outputVideoWriter = cv2.VideoWriter(outputVideoPath, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

        outputVideoWriter.write(img)

    if outputVideoWriter:
        outputVideoWriter.release()

    # Step 4: reattach the audio to the final upscaled video (if you have audio)

    finalProcessedOutputVideo = (f"/workspace/store/{video_id}_{target_lang_code}_upscaled{video_extension}")

    # TODO handle cases for different video format as here audio only for mp4
    merge_audio_command = ["ffmpeg", "-y", "-loglevel", "error", "-i", outputVideoPath, "-i", audio, "-c:v", "copy",
                           "-c:a", "aac", "-strict", "experimental", finalProcessedOutputVideo]
    subprocess.run(merge_audio_command, check=True)

    os.remove(outputVideoPath)

    return finalProcessedOutputVideo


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

    try:
        target_lang_list = args.target_languages.split(",")
    except:
        target_lang_list = args.target_languages

    # Initialize local file manager
    manager = LocalFileManager("/workspace/store", "/workspace/mount")

    # dubbed audio, video
    dubbed_info = {}
    for target_lang in target_lang_list:
        dubbed_audio = f"{args.video_id}_{target_lang}_dubbed.wav"
        dubbed_video = f"{args.video_id}_{target_lang}_lipsynced{args.video_extension}"

        dubbed_audio_path = manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                             args.video_extension, dubbed_audio)
        dubbed_video_path = manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                             args.video_extension, dubbed_video)

        dubbed_info[target_lang] = {"audio": dubbed_audio_path, "video": dubbed_video_path}

    for target_lang_code, path_dict in dubbed_info.items():
        upscaled_video = create_upscaled_lipsynced_video(path_dict["audio"], path_dict["video"], args.video_id,
                                                         target_lang_code, args.video_extension)

        manager.upload_file(args.organization_id, args.project_id, args.video_id, args.video_name, args.video_extension,
                            upscaled_video)

        os.remove(path_dict["audio"])
        os.remove(path_dict["video"])
    shutil.rmtree("/workspace/store/cmp")
    shutil.rmtree("/workspace/store/cropped_faces")
    shutil.rmtree("/workspace/store/frames")
    shutil.rmtree("/workspace/store/restored_faces")
    shutil.rmtree("/workspace/store/restored_images")

    # Send back progress report
    service_connector.send_service_update(args.request_id, data, {})


if __name__ == "__main__":
    main()

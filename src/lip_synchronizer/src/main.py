import argparse
import os
import subprocess

from sal import LocalFileManager

from common.src import service_connector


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

    print(target_lang_list)

    # Initialize local file manager
    manager = LocalFileManager("/workspace/store", "/workspace/mount")

    # dubbed audio
    dubbed_audios = {}
    for target_lang in target_lang_list:
        dubbed_audio = f"{args.video_id}_{target_lang}_dubbed.wav"
        dubbed_audio_path = manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                             args.video_extension, dubbed_audio)
        dubbed_audios[target_lang] = dubbed_audio_path

    print(dubbed_audios)

    # silent video
    silent_video = f"{args.video_id}_silent{args.video_extension}"
    silent_video_path = manager.get_file(args.organization_id, args.project_id, args.video_id, args.video_name,
                                         args.video_extension, silent_video)

    outfile = "/workspace/store"

    for target_lang_code, audio_path in dubbed_audios.items():
        outfile = os.path.join(outfile, f"{args.video_id}_{target_lang_code}_lipsynced{args.video_extension}")

        command = ["python3", "/workspace/Wav2Lip/inference.py", "--checkpoint_path",
                   "/workspace/Wav2Lip/checkpoints/wav2lip_gan.pth", "--face", f"{silent_video_path}", "--audio",
                   f"{audio_path}", "--outfile", outfile]

        result = subprocess.run(command, check=True)

        if result.returncode != 0:
            additional_data = {"return_code": result.returncode}
            service_connector.send_service_update(args.request_id, data, additional_data,
                                                  Exception("Unknown error in lipsyncing inference script"))

        manager.upload_file(args.organization_id, args.project_id, args.video_id, args.video_name, args.video_extension,
                            outfile)

        os.remove(audio_path)

    os.remove(silent_video_path)

    # Send back progress report
    service_connector.send_service_update(args.request_id, data, {})


if __name__ == "__main__":
    main()

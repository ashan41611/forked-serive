import argparse


def main():
    # Initialize the parser
    parser = argparse.ArgumentParser()

    # Add arguments
    parser.add_argument("--organization_id", type=str, required=True, help="Path to the location")
    parser.add_argument("--project_id", type=str, required=True, help="ID of the uploaded video")
    parser.add_argument("--video_name", type=str, required=True, help="Path to the location")
    parser.add_argument("--video_id", type=str, required=True, help="ID of the uploaded video")
    parser.add_argument("--video_extension", type=str, required=True, help="Path to the location")
    parser.add_argument("--source_language", type=str, required=True,
                        help="Majority Source Language of Uploaded Video", )
    parser.add_argument("--target_languages", type=str, required=True, help="Target Language of Uploaded Video", )
    parser.add_argument("--request_id", type=str, required=True)
    # Parse the arguments
    args = parser.parse_args()

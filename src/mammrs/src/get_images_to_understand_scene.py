import base64
import subprocess

from captions.captions import DubbingCaptions
from openai import OpenAI

client = OpenAI()


def get_description(encoded_image: str, question: Question):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": {"text"},
                        "text": "{}".format(),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"},
                    },
                ],
            }
        ],
    )

    print(response.choices[0])
    return


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def extract_image(video_path: str, start_time: str, end_time: str):
    output_image = ""

    ffmpeg_command = ["ffmpeg", "-i", video_path, "-vf",
                      f"select='between(t,{start_time},{end_time})',setpts=N/(FRAME_RATE*TB)", "-vframes", "1", "-q:v",
                      "2", output_image]
    subprocess.run(ffmpeg_command, check=True)

    return output_image


def get_explanation_of_previous_images_to_understand_scene(collection: DubbingCaptions, start_dialogue: int,
                                                           current_dialogue: int, questions: Questions, ):
    """get a list of image embeddings from start to current dialogue

    Arguments:
        collection -- _description_
        start_dialogue -- _description_
        current_dialogue -- _description_

    Returns:
        list_of_images -- image embeddings as a List
    """
    silent_video_path = "{}_silent.mp4".format(collection.video_id)
    previous_images = {}

    for id, dialogue in collection.speech_segments.items():
        if id >= start_dialogue and id <= current_dialogue:
            start_time = dialogue.start_time
            end_time = dialogue.start_time + dialogue.duration
            image_path = extract_image(silent_video_path, start_time, end_time)

            base64_image = encode_image(image_path)

            answers = get_description(base64_image)

            previous_images[questions] = answers

    return previous_images


def get_next_dialogues(collection: DubbingCaptions, current_dialogue: int, end_dialogue: int):
    """get a list of transcriptions from current to end dialogue id

    Arguments:
        collection -- _description_
        end_dialogue -- _description_
        current_dialogue -- _description_

    Returns:
        next dialogues -- Transcriptions as a List of str
    """
    next_dialogues = []

    for id, dialogues in collection.speech_segments.items():
        if id >= current_dialogue and id <= end_dialogue:
            next_dialogues.append(dialogues.transcription)

    return next_dialogues

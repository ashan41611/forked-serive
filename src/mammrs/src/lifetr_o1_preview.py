import json
import os
from textwrap import dedent

from captions.captions import DubbingCaptions, SpeechSegment
from openai import OpenAI

from get_names import get_info_of_the_cast
from get_sequential_dialogues import get_next_dialogues, get_previous_dialogues
from get_whisper_english_translation import get_whisper_any_to_english_translation

client = OpenAI()

MODEL = os.getenv("GPT_MODEL")


def start_names_context_whisper_any_agent(collection: DubbingCaptions, id: int, current_dialogue: SpeechSegment):
    messages = []

    developer_prompt = """
        The user has an Automatic Speech Recognition (ASR) transcription that contains errors such as
        substitutions, insertions, and deletions. Your task is to review and correct the transcription
        errors to make the text as accurate as possible.

        ## tools:
        - "name": "get_previous_dialogues",
        "description": "Get a list of transcriptions/dialogues from dialogue number chosen to current dialogue
        number. Use this first to gain context from prior dialogues."
        "arguments": {
                "start_dialogue": {
                    "type": "integer",
                    "description": "The dialogue number from which to start \
                        getting transcriptions/dialogues. Lowest number if 1.",
                }
            }

        - "name": "get_next_dialogues",
        "description": "Get a list of transcriptions/dialogues from current dialogue number to chosen dialogue
        number. Use this next to understand subsequent context."
        "arguments": {
                "end_dialogue": {
                    "type": "integer",
                    "description": "The dialogue number till which to get \
                                    transcriptions/dialogues. Highest number \
                                    is length of speech segments.",
                }
            }

        - "name": "get_whisper_any_to_english_translation",
        "description": "Returns a translation for the current dialogue achieved from Whisper's any-to-English
        feature. Use this as a fallback when context remains unclear or ambiguous."
        "arguments: {}"

        - "name": "get_info_of_the_cast",
        "description": "Get the names of the roles in this drama and gender of the actors. Use this
        only if role-related errors are suspected."
        "arguments": {
                "drama_name": {
                    "type": "string",
                    "description": "Name of the drama",
                },
                "source_language": {
                    "type": "string",
                    "description": "Major language spoken in the drama",
                },
            }

        # Tool Prioritization:
        1. Use `get_previous_dialogues` first for immediate context from prior dialogues.
        2. Use `get_next_dialogues` next for subsequent context.
        3. Use `get_whisper_any_to_english_translation` as a fallback when context remains unclear.
        4. Use `get_info_of_the_cast` only for role-specific corrections.

        # Once you have developed an understanding of the situation in which the dialogues are being spoken:
        
        - Identify if any correction is required using context, if no correction required just return
        original sentence as is and add no explanation
        - If a correction need identified then fix the typo/error, especially focusing on words
        with probabilities less than 0.7.
        - Consider the immediate neighbors of low-probability words, as they may also contain errors
        even if their probabilities are higher than 0.7.
        - Replace incorrect words with contextually accurate words based on your understanding and add no explanation
        - If context is unclear due to incomplete transcription, provide a reasonable estimate to fix wrong words,
        but if it is not clear how to correct low-probability words, copy the original transcript/dialogue in the response
        and add no explanation
        """

    messages.append({"role": "user", "content": dedent(developer_prompt)})

    user_prompt = f"""
        The dialogue to fix is: '{current_dialogue.transcription}'. This has id {id} and word details are:
        {[
        (id, word.word, word.probability) if word.probability < 0.7 else (id, word.word)
        for id, word in current_dialogue.word_details.items()
    ]}.

        The dialogue number ranges from 1 to {len(collection._speech_segments)}"""

    messages.append({"role": "user", "content": dedent(user_prompt)})

    loop = 0
    while True:
        loop += 1
        if loop >= 5:
            break

        completion = client.chat.completions.create(model=MODEL, messages=messages)

        finish_reason = completion.choices[0].finish_reason

        # If the finish_reason == "stop",
        # that means we've got a final textual answer in .message.content
        if finish_reason == "stop":
            messages.append(completion.choices[0].message)
            # The final textual answer is here
            final_answer = completion.choices[0].message.content
            print(current_dialogue.transcription)
            print(final_answer)
            # current_dialogue.transcription = final_answer
            break

        if completion.choices[0].finish_reason == "tool_calls" and completion.choices[0].message.refusal is None:
            messages.append(completion.choices[0].message)

            for tool_call in completion.choices[0].message.tool_calls:
                function_id = tool_call.id
                function_name = tool_call.function.name

                if function_name == "get_info_of_the_cast":

                    # # can validate with such code as well:
                    # function_names_args = ["add_to_a_rand_number", "number_to_add"]
                    # if function_name in function_names_args:
                    #     for function_argument, value in argument_dict.items():
                    #         if function_argument not in function_names_args:
                    #             raise ValidationError("Wrong Argument")
                    # else:
                    #     raise ValidationError("Wrong Function name")

                    argument_dict = json.loads(completion.choices[0].message.tool_calls[0].function.arguments)

                    try:
                        drama_name = argument_dict["drama_name"]
                        source_language = argument_dict["source_language"]

                        result = get_info_of_the_cast(drama_name, source_language)

                        cast = {}

                        for id, actor in enumerate(result):
                            cast[id] = {
                                "actor_name": actor.actor_name,
                                "actor_gender": actor.gender.value,
                                "role_name": actor.role_name,
                            }
                    except:
                        cast = None

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": function_id,
                            "name": function_name,
                            "content": json.dumps(cast, ensure_ascii=False),
                        }
                    )

                elif function_name == "get_previous_dialogues":

                    argument_dict = json.loads(completion.choices[0].message.tool_calls[0].function.arguments)
                    try:
                        start_dialogue = int(argument_dict["start_dialogue"])

                        pre_dialogues = get_previous_dialogues(collection, start_dialogue, id)
                    except:
                        pre_dialogues = None

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": function_id,
                            "name": function_name,
                            "content": json.dumps(pre_dialogues, ensure_ascii=False),
                        }
                    )

                elif function_name == "get_next_dialogues":

                    argument_dict = json.loads(completion.choices[0].message.tool_calls[0].function.arguments)
                    try:
                        end_dialogue = int(argument_dict["end_dialogue"])

                        next_dialogues = get_next_dialogues(collection, id, end_dialogue)
                    except:
                        next_dialogues = None

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": function_id,
                            "name": function_name,
                            "content": json.dumps(next_dialogues, ensure_ascii=False),
                        }
                    )

                elif function_name == "get_whisper_any_to_english_translation":

                    any_to_english = get_whisper_any_to_english_translation(collection, id)

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": function_id,
                            "name": function_name,
                            "content": any_to_english,
                        }
                    )

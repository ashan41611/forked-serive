import json
import os
from typing import List

from captions.captions import Segment

from openai import OpenAI
from google import genai
from google.genai import types
from pydantic import BaseModel

from common.src.gemini_configuration import configure_genai

# call open ai api prompt
client = OpenAI()
client_gemini = configure_genai(os.getenv("GEMINI_API_KEY"))
GEMINI_MODEL = os.getenv("GEMINI_MODEL")


class Dialogue(BaseModel):
    original_dialogue: str
    broken_dialogues: List[str]


def split_dialogue_openai(segment: Segment, chunk_count: int) -> List[str]:
    word_length = len(segment.text.split())

    prompt = f"""
    Divide this {segment.text} into {chunk_count} chunks, each chunk should make sense when read individually

    Instructions:
    - Do not add any word to broken dialogues that did not exist in original dialogue
    - The current original dialogue has {word_length} words. The combined words of all broken
      dialogues should also be exactly equal to {word_length}
    - Try to make sure broken dialogues have equal number of characters
    - No broken dialogue should be empty
    - Try to avoid single word broken dialogues
    - Just output the broken Dialogues, DO NOT rephrase the instructions

    Expected Output:
    class Dialogue(BaseModel):
        original_dialogue: str
        broken_dialogues: List[str]
    """

    system_prompt = ("""
        You are a context understander and subtitling expert. Your job is to make subtitle reading easier.
        Divide very long dialogues into smaller dialogues so that user can easily read the subtitles.
        No smaller dialogue should be so small that it remains on screen for very small time and makes
        reading subtitle difficult
        """)

    # TODO use latest model
    completion = client.beta.chat.completions.parse(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        response_format=Dialogue,  # Assuming you have a specific structured output format
        max_tokens=16384,  # Add max_tokens if it's supported by this method
    )

    input_tokens = completion.usage.prompt_tokens
    output_tokens = completion.usage.completion_tokens

    # Print the response
    results = completion.choices[0].message.parsed

    return results.broken_dialogues, input_tokens, output_tokens


def split_dialogue_gemini(segment: Segment, chunk_count: int) -> List[str]:
    word_length = len(segment.text.split())

    user_prompt = f"""
    Divide this {segment.text} into {chunk_count} chunks, each chunk should make sense when read individually

    Instructions:
    - Do not add any word to broken dialogues that did not exist in original dialogue
    - The current original dialogue has {word_length} words. The combined words of all broken
      dialogues should also be exactly equal to {word_length}
    - Try to make sure broken dialogues have equal number of characters
    - No broken dialogue should be empty
    - Try to avoid single word broken dialogues
    - Just output the broken Dialogues, DO NOT rephrase the instructions

    Expected Output:
    class Dialogue(BaseModel):
        original_dialogue: str
        broken_dialogues: List[str]
    """

    system_prompt = """
        You are a context understander and subtitling expert. Your job is to make subtitle reading easier.
        Divide very long dialogues into smaller dialogues so that user can easily read the subtitles.
        No smaller dialogue should be so small that it remains on screen for very small time and makes
        reading subtitle difficult.
        """

    contents = [user_prompt]

    completion = client_gemini.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=genai.types.Schema(
                type=genai.types.Type.OBJECT,
                required=["Dialogue"],
                properties={
                    "Dialogue": genai.types.Schema(
                        type=genai.types.Type.ARRAY,
                        items=genai.types.Schema(
                            type=genai.types.Type.OBJECT,
                            required=["original_dialogue", "broken_dialogues"],
                            properties={
                                "original_dialogue": genai.types.Schema(
                                    type=genai.types.Type.STRING,
                                ),
                                "broken_dialogues": genai.types.Schema(
                                    type=genai.types.Type.ARRAY,
                                    items=genai.types.Schema(
                                        type=genai.types.Type.STRING,
                                    ),
                                ),
                            },
                        ),
                    ),
                },
            ),
        )
    )

    input_tokens = completion.usage_metadata.prompt_token_count
    output_tokens = completion.usage_metadata.thoughts_token_count + completion.usage_metadata.candidates_token_count

    # Print the response
    results = completion.text
    results_json = json.loads(results)

    return results_json["Dialogue"][0]["broken_dialogues"], input_tokens, output_tokens

from typing import List

from captions.captions import Segment
from openai import OpenAI
from pydantic import BaseModel

# call open ai api prompt
client = OpenAI()


class OutPut(BaseModel):
    original_sentence: str
    broken_sentences: List[str]


def breaker(segment: Segment, chunk_num: int) -> List[str]:
    word_length = len(segment.text.split())

    prompt = f"""
    Divide this {segment.text} into {chunk_num} chunks, each chunk should make sense when read individually

    Instructions:
    - Do not add any word to broken sentences that did not exist in original sentence
    - The current original sentence has {word_length} words. The combined words of all broken
      sentences should also be exactly equal to {word_length}
    - Try to make sure chunks not smaller than 30 characters
    - No broken sentence should be empty
    - Try to avoid single word broken sentences

    Expected Output:
    class OutPut(BaseModel):
        original_sentence: str
        broken_sentences: List[str]
    """

    system_prompt = (
        "You are a context understander and subtitling expert."
        "Your job is to divide very long dialogues into broken sentences to make subtitle reading easier."
    )

    # TODO use latest model
    completion = client.beta.chat.completions.parse(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        response_format=OutPut,  # Assuming you have a specific structured output format
        max_tokens=16384,  # Add max_tokens if it's supported by this method
    )

    # Print the response
    results = completion.choices[0].message.parsed

    return results.broken_sentences

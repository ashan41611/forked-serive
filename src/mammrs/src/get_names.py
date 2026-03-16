# pip install openai
from enum import Enum
from typing import List

from openai import OpenAI
from pydantic import BaseModel

# call open ai api prompt
client = OpenAI()


class Gender(Enum):
    Male = "male"
    Female = "female"


class ActorDetails(BaseModel):
    actor_name: str
    role_name: str
    gender: Gender


class Cast(BaseModel):
    cast: List[ActorDetails]


def get_info_of_the_cast(drama_name, source_language):
    match source_language:
        case "ur":
            source_language = "urdu"
        case "en":
            source_language = "english"

    prompt = f"""
    Get cast names, gender(male or female) and roles they play for {drama_name}.
    Write the actor details in {source_language}. If any information not found, just 
    write 'not found' against the key instead of deviating from expected output.

    Expected Output:
    class Gender(Enum):
        Male = "male"
        Female = "female"

    class ActorDetails(BaseModel):
        actor_name: str
        role_name: str
        gender: Gender

    class Cast(BaseModel):
        cast: List[ActorDetails]
    """

    # TODO use latest model
    completion = client.beta.chat.completions.parse(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are an expert web searcher"},
            {"role": "user", "content": prompt},
        ],
        response_format=Cast,
        max_tokens=16384,
    )

    # Print the response
    results = completion.choices[0].message.parsed

    return results.cast

# cast = get_info_of_the_cast("parizad", "ur")

# for detail in cast:
#     print(detail.actor_name)
#     print(detail.gender)
#     print(detail.role_name)

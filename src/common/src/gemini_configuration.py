import os

from google import genai
from google.genai import types

from common.src.enums import ApiType

# TODO will it raise an error if the environment variable is not set?
# TODO will this script raise an error in module where genai not  installed
API_TYPE = os.getenv("API_TYPE")


def configure_genai(gemini_identifier: str) -> genai.Client:
    """Configures Google Generative AI."""
    if API_TYPE == ApiType.GEMINI_DEVELOPER:
        client = genai.Client(api_key=gemini_identifier, http_options=types.HttpOptions(api_version='v1alpha'))
    elif API_TYPE == ApiType.VERTEX:
        client = genai.Client(
            vertexai=True,
            project=gemini_identifier,
            location="us-central1",
            http_options=types.HttpOptions(api_version='v1')
        )
    else:
        raise Exception("Invalid API_TYPE specified. value {}".format(API_TYPE))
    return client

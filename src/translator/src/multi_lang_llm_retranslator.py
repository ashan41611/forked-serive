import argparse
import json
import logging.handlers
import os
from typing import List, Optional

from captions.captions import DubbingCaptions, Emotion, Segment, SegmentsInfo, Sentence
from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel

from common.src import smpte_converter
from common.src.schemas import (ModifiedMonologues, Monologue, MonologueInfo, NewSegment,
                                RegenTranslationResponse, RegenTranslationWorkflowRequest, VideoMetadata)
from common.src.utils import MiscUtils
from common.src.gemini_configuration import configure_genai
from translator.src.translation_normalizer import normalize_translations

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)


class Dialogue(BaseModel):
    transcription_text: str
    translation_text: str


def translate_single_dialogue_with_context(source_lang: str, target_lang: str, transcription_text: str,
                                           dialogues_before: List[str], dialogues_after: List[str]):
    # call open ai api prompt
    client = OpenAI()

    # Define the prompt
    prompt = f"""
    I have a transcription line in {source_lang}.
    Create the {target_lang} translation of this line.
    Some dialogues before and after the transcription line are also given. Use these dialogues to make sense of the conversation.
    The translated line should be coherent and consistent with the original transcribed line and must match in tone and feelings of the conversation.
    The length of translated line should on average match the length of transcribed line.
    Do not compromise tone, context or feelings in order to match lengths of both lines.


    Instructions:
    1. Use the original {source_lang} line to understand the overall context, meaning, and flow of the conversation.
    2. Translate transcribed line into {target_lang} while ensuring it is coherent and consistent with the semantic context of transcribed line.
    3. Ensure the translation matches the length and tone of the transcribed line.
    4. Strictly follow the format in expected outcome provided after this text.

    lines before the {source_lang} line to translate:
    {dialogues_before}

    Original {source_lang} transcription text to translate:
    {transcription_text}

    lines after the {source_lang} transcription text to translate:
    {dialogues_after}

    Task:
    You must translate each {source_lang} line into {target_lang}, taking into account the overall context.
    The translated line should capture the overall meaning, flow, and sentiment of the original line.
    Ensure each translation is on average not longer than the original {source_lang} line. Output should have no introductory lines,
    and should not be empty line.

    Expected Output:
    class Dialogue(BaseModel):
        transcription_text: str
        translation_text: str
    """

    logger.debug("prompt: {}".format(prompt))

    completion = client.beta.chat.completions.parse(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are an expert translator."},
            {"role": "user", "content": prompt},
        ],
        response_format=Dialogue,  # Assuming you have a specific structured output format
        max_tokens=16384,  # Add max_tokens if it's supported by this method
    )

    # Print the response
    results = completion.choices[0].message.parsed
    # print (results)
    # print(tgt_lang)
    # print(results.translated_line)

    # return a dictionary where the key is target language and value is generated transcription

    return results.translation_text


def translate_single_dialogue_with_context_gemini(source_lang: str, target_lang: str, transcription_text: str,
                                                  dialogues_before: List[str], dialogues_after: List[str]):
    # call open ai api prompt
    client_gemini = configure_genai(os.getenv("GENAI_API_KEY"))
    GEMINI_MODEL = os.getenv("GEMINI_MODEL")

    # Define the prompt
    prompt = f"""
    I have a transcription line in {source_lang}.
    Create the {target_lang} translation of this line.
    Some dialogues before and after the transcription line are also given. Use these dialogues to make sense of the conversation.
    The translated line should be coherent and consistent with the original transcribed line and must match in tone and feelings of the conversation.
    The length of translated line should on average match the length of transcribed line.
    Do not compromise tone, context or feelings in order to match lengths of both lines.


    Instructions:
    1. Use the original {source_lang} line to understand the overall context, meaning, and flow of the conversation.
    2. Translate transcribed line into {target_lang} while ensuring it is coherent and consistent with the semantic context of transcribed line.
    3. Ensure the translation matches the length and tone of the transcribed line.
    4. Strictly follow the format in expected outcome provided after this text.

    lines before the {source_lang} line to translate:
    {dialogues_before}

    Original {source_lang} transcription text to translate:
    {transcription_text}

    lines after the {source_lang} transcription text to translate:
    {dialogues_after}

    Task:
    You must translate each {source_lang} line into {target_lang}, taking into account the overall context.
    The translated line should capture the overall meaning, flow, and sentiment of the original line.
    Ensure each translation is on average not longer than the original {source_lang} line. Output should have no introductory lines,
    and should not be empty line.

    Expected Output:
    class Dialogue(BaseModel):
        transcription_text: str
        translation_text: str
    """

    logger.debug("prompt: {}".format(prompt))

    contents = [prompt]

    completion = client_gemini.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=genai.types.Schema(
                type=genai.types.Type.OBJECT,
                required=["Dialogue"],
                properties={
                    "Dialogue": genai.types.Schema(
                        type=genai.types.Type.ARRAY,
                        items=genai.types.Schema(
                            type=genai.types.Type.OBJECT,
                            required=["transcription_text", "translation_text"],
                            properties={
                                "transcription_text": genai.types.Schema(
                                    type=genai.types.Type.STRING,
                                ),
                                "translation_text": genai.types.Schema(
                                    type=genai.types.Type.STRING,
                                ),
                            },
                        ),
                    ),
                },
            ),
        )
    )

    results = completion.text
    results_json = json.loads(results)

    return results_json["Dialogue"][0]["translation_text"]


def retranslate_monologues(request_id: str, data: RegenTranslationWorkflowRequest):
    """
    Retranslates multiple monologues/sentences with their context.
    Each sentence is retranslated using surrounding context to maintain conversation flow.

    Args:
        request_id: Unique identifier for the request
        data: RegenTranslationWorkflowRequest containing sentences to retranslate and their context

    Returns:
        RegenTranslationResponse containing retranslated sentences with timing information
    """
    logger.info("{} Starting retranslation of monologues".format(request_id))

    regen_response = RegenTranslationResponse(**data.model_dump())

    for modified_monologue in data.modified_monologues:
        if data.media_localization_metadata.base_language is not None and data.translate_from != data.media_localization_metadata.base_language:
            all_languages = [data.media_localization_metadata.base_language] + data.media_localization_metadata.target_languages
        else:
            all_languages = data.media_localization_metadata.target_languages

        # Create DubbingCaptions for this entity's context
        captions = DubbingCaptions(
            data.media_localization_metadata.organization_id,
            data.media_localization_metadata.project_id,
            data.media_localization_metadata.video_id,
            data.media_localization_metadata.video_name,
            all_languages
        )

        target_sentence: Optional[Sentence] = None

        # Add only the context sentences for this entity
        for sentence in modified_monologue.context:
            segment_info = SegmentsInfo()

            # Add segments from transcription
            for segment_data in sentence.translate_from.segments:
                segment = Segment(text=segment_data.text, start_time=segment_data.start_time,
                                  end_time=segment_data.end_time, video_fps=data.media_localization_metadata.video_fps)
                segment.speaker_id = segment_data.speaker_id
                segment.emotion = Emotion(segment_data.emotion)

                segment_info.add_segment(segment)

            # Create and add sentence to captions
            new_sentence = Sentence(start_time=segment_info.get_segment_by_id(1).start_time,
                                    end_time=segment_info.get_segment_by_id(len(segment_info.segments)).end_time)
            new_sentence.transcription = segment_info

            # TODO: Captions should be adding this it self. adding empty entries in translation
            for lang_code in data.media_localization_metadata.target_languages:
                new_sentence.translation[lang_code] = SegmentsInfo()

            captions.add_sentence(new_sentence)

            if sentence.sentence_id == modified_monologue.sentence_id:
                target_sentence = new_sentence

        # Get the sentence to retranslate
        if not target_sentence:
            logger.warning("{} Could not find sentence with ID {} to retranslate".format(request_id,
                                                                                         modified_monologue.sentence_id))
            continue

        sentences_before = []
        sentences_after = []
        found = False
        for key, sentence in captions.sentences.items():
            if key == modified_monologue.sentence_id:
                found = True

            if not found:
                sentences_before.append(sentence.transcription._text)
            else:
                sentences_after.append(sentence.transcription._text)

        # Translate for each language (Base + Target) if doing for both
        for lang_code in all_languages:
            source_lang_string = MiscUtils.get_language_string(data.media_localization_metadata.source_language)
            target_language = MiscUtils.get_language_string(lang_code)

            # Translate with context
            translated_text = translate_single_dialogue_with_context_gemini(source_lang_string,
                                                                            target_language,
                                                                            target_sentence.transcription._text,
                                                                            sentences_before, sentences_after)

            segment_info = SegmentsInfo()
            segment_info.add_segment(Segment(translated_text, target_sentence.start_time, target_sentence.end_time,
                                             video_fps=data.media_localization_metadata.video_fps))
            target_sentence.translation[lang_code] = segment_info

        # Here the captions instance now has translations against their language codes
        normalize_translations(request_id, captions, data, all_languages)

        regen_response.translations[modified_monologue.sentence_id] = smpte_converter.get_sentence_in_smpte(
            target_sentence, data.media_localization_metadata.video_fps)

    logger.info("{} Completed retranslation of monologues".format(request_id))

    return regen_response, {}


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

    # TODO simplify
    # segment = [NewSegment()]
    # list_of_segment = [Monologue(segments=[segment])]
    # list_of_segments_inside_a_sentence = list_of_segment
    # list_of_redundant_class_holding_list_of_segments = [MonologueInfo(sentence_id=450, translate_from=list_of_segments_inside_a_sentence)]
    # modified_sentence = ModifiedMonologues(sentence_id=450, context=list_of_redundant_class_holding_list_of_segments)
    # list_of_modified_sentence = [modified_sentence]
    # modified_sentences = list_of_modified_sentence

    # Sample data from your log (extracted and filled in)
    monologue_data = [
        {
            "sentence_id": 94957,
            "segments": [
                {
                    "start_time": "00:00:03:028",
                    "end_time": "00:00:04:028",
                    "text": "آج کے مہنگے دور میں بھی، اگر کوئی تلاش کرے تو اسے اب بھی کچھ پرانی مگر مؤثر اور معیاری گولیاں بازار میں ایسی ل ست ہں جو صرف  یا سو روپے میں دستیاب ہوتی ہیں، حالانکہ زیادہ تر ادویات کی قیمتیں بہتڑھ چکی ہیں اور معیار بھی ہمیشہ بہتر نہیں ہوتا۔",
                    "speaker_id": "110",
                    "emotion": "neutral"
                }
            ]
        },
        {
            "sentence_id": 94958,
            "segments": [
                {
                    "start_time": "00:00:05:028",
                    "end_time": "00:00:06:028",
                    "text": "چلو میٹنگ اوور",
                    "speaker_id": "-1",
                    "emotion": "neutral"
                }
            ]
        }
    ]

    modified_sentences = []

    for entry in monologue_data:
        sentence_id = entry["sentence_id"]
        segments = []

        for seg in entry["segments"]:
            segment = NewSegment(
                start_time=seg["start_time"],
                end_time=seg["end_time"],
                text=seg["text"],
                speaker_id=seg["speaker_id"],
                emotion=seg["emotion"]
            )
            segments.append(segment)

        monologue = Monologue(segments=segments)
        monologue_info = MonologueInfo(sentence_id=sentence_id, translate_from=monologue)
        modified = ModifiedMonologues(sentence_id=sentence_id, context=[monologue_info])
        modified_sentences.append(modified)

    video_metadata = VideoMetadata(organization_id=args.organization_id, project_id=args.project_id,
                                   project_name=args.project_name, video_id=args.video_id, video_path=args.video_path,
                                   video_fps=args.video_fps, source_language=args.source_language,
                                   base_language=args.base_language, target_languages=args.target_languages,
                                   video_name="getting from back end, why not from video path ")

    translate_from = args.source_language  # could be base lang as well

    payload = RegenTranslationWorkflowRequest(media_localization_metadata=video_metadata, translate_from=translate_from,
                                              modified_monologues=modified_sentences)

    retranslate_monologues(args.request_id, payload)

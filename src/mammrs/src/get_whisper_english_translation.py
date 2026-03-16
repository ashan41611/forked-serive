from captions.captions import DubbingCaptions


def get_whisper_any_to_english_translation(collection: DubbingCaptions, current_dialogue: int):
    """Returns any-to-english whisper translation for single dialogue

    Arguments:
        collection -- _description_
        current_dialogue --
    """
    dialogue = collection.get_dialogue_by_id(int(current_dialogue))
    if "whisper_en" in dialogue.translation:
        any_to_english = dialogue.translation["whisper_en"].translated_text
    else:
        any_to_english = None

    return any_to_english

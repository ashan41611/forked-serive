from captions.captions import DubbingCaptions


def get_previous_dialogues(collection: DubbingCaptions, start_dialogue: int, current_dialogue: int):
    """get a list of transcriptions from start to current dialogue

    Arguments:
        collection -- _description_
        start_dialogue -- _description_
        current_dialogue -- _description_

    Returns:
        previous dialogues -- Transcriptions as a List of str
    """
    previous_dialogues = []

    for id, dialogue in collection.speech_segments.items():
        if int(start_dialogue) <= int(id) <= int(current_dialogue):
            previous_dialogues.append(dialogue.transcription)

    return previous_dialogues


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

    for id, dialogue in collection.speech_segments.items():
        if int(id) >= int(current_dialogue) and id <= end_dialogue:
            next_dialogues.append(dialogue.transcription)

    return next_dialogues

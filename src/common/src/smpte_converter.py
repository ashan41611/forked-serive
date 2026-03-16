from captions.captions import DubbingCaptions, Sentence

from common.src.utils import TimeUtils


# TODO: Delete this file and use the to_json(TimeFormat enum) method to get the sentences in SMPTE directly.
def get_sentences_in_smpte(captions: DubbingCaptions, video_fps: float):
    sentences = []
    for sentence in captions.sentences.values():
        sentence_dict = get_sentence_in_smpte(sentence, video_fps)
        sentences.append(sentence_dict)
    return sentences


def get_sentence_in_smpte(sentence: Sentence, video_fps: float):
    sentence_dict = sentence.to_json()
    # Convert main sentence times
    sentence_dict["start_time"] = TimeUtils.seconds_to_smpte(sentence_dict["start_time"], video_fps)
    sentence_dict["end_time"] = TimeUtils.seconds_to_smpte(sentence_dict["end_time"], video_fps)

    # Convert transcription segment times
    if "transcription" in sentence_dict and "segments" in sentence_dict["transcription"]:
        for segment in sentence_dict["transcription"]["segments"]:
            segment["start_time"] = TimeUtils.seconds_to_smpte(segment["start_time"], video_fps)
            segment["end_time"] = TimeUtils.seconds_to_smpte(segment["end_time"], video_fps)

    # Convert translation segment times for each language
    if "translation" in sentence_dict:
        for lang in sentence_dict["translation"]:
            if "segments" in sentence_dict["translation"][lang]:
                for segment in sentence_dict["translation"][lang]["segments"]:
                    segment["start_time"] = TimeUtils.seconds_to_smpte(segment["start_time"], video_fps)
                    segment["end_time"] = TimeUtils.seconds_to_smpte(segment["end_time"], video_fps)

    return sentence_dict

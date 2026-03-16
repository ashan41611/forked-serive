class TimeUtils:
    @staticmethod
    def seconds_to_smpte(time, video_fps):
        integer_seconds = int(time)
        fractional_seconds = time - integer_seconds
        hours = integer_seconds // 3600
        minutes = (integer_seconds % 3600) // 60
        secs = integer_seconds % 60
        frames = round(fractional_seconds * video_fps)

        # Determine frame padding based on video_fps digits
        # back end requested 000 frames in all cases
        frame_padding = 3 if video_fps >= 100 else 3

        return f"{hours:02}:{minutes:02}:{secs:02}:{frames:0{frame_padding}}"

    @staticmethod
    def smpte_to_seconds(smpte: str) -> float:
        """Converts a HH:MM:SS.mm time string to seconds."""
        parts = smpte.split(':')
        if len(parts) == 3:
            hours, minutes, seconds = parts
        elif len(parts) == 2:
            hours = 0
            minutes, seconds = parts
        else:
            raise ValueError("Invalid time format")
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    @staticmethod
    def seconds_to_ms(seconds: float) -> str:
        """Converts seconds to a HH:MM:SS.mm SMPTE-style time string."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02}:{minutes:02}:{secs:06.3f}"

    @staticmethod
    def seconds_to_srt_time(seconds: str) -> str:
        # Convert seconds to hours, minutes, seconds, and milliseconds
        seconds = float(seconds)
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        seconds = seconds % 60
        only_seconds = int(seconds)
        milliseconds = int(seconds * 1000 - only_seconds * 1000)

        # Format the time string in SRT format
        return f"{hours:03}:{minutes:02}:{only_seconds:02},{milliseconds:03}"


class MiscUtils:
    @staticmethod
    def get_language_string(target_language: str):
        match target_language:
            case "ar":
                return "saudi local dialect arabic"
            case "en":
                return "english"
            case "ru":
                return "russian"
            case "ur":
                return "urdu"
            case "es":
                return "spanish"
            case _:
                return target_language

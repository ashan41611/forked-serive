from enum import Enum


class RequestStatus(str, Enum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


# region LLM Selection
class ApiType(str, Enum):
    GEMINI_DEVELOPER = "gemini_developer"
    VERTEX = "vertex"


class ModelSelection(str, Enum):
    GEMINI = "gemini"
    GPT = "gpt"

# endregion

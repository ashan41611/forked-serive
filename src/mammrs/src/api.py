import logging
import os
import subprocess

import uvicorn
from fastapi import FastAPI, Request

from common.src import service_connector
from common.src.schemas import BasePayload

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGER_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGER_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)

app = FastAPI()


# Create a POST endpoint to receive JSON data
@app.post("/process/")
async def process_request(data: BasePayload, request: Request):
    request_id = request.headers.get("X-Request-ID")
    result = subprocess.run(
        ["python3", "/workspace/fix_main.py", "--organization_id", data.organization_id, "--project_id",
         data.project_id, "--video_name", data.video_name, "--video_id", data.video_id, "--video_extension",
         data.video_extension, "--source_language", data.source_language, "--target_languages", data.target_languages,
         "--project_name", data.project_name, "--request_id", request_id])

    if result.returncode != 0:
        additional_data = {"return_code": result.returncode}
        service_connector.send_service_update(request_id, data, additional_data,
                                              Exception("Unknown error in update transcription request"))


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=5006, reload=False)

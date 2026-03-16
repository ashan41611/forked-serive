import logging.handlers
import os
import traceback

import uvicorn
from fastapi import FastAPI, Request
from starlette.background import BackgroundTasks

from common.src import service_connector
from common.src.schemas import BasePayload
from diarizer_after_llm.src.diairzer_gemini import process_audio

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)

app = FastAPI()


def call_diarizer_after_llm(request_id: str, data: BasePayload):
    try:

        response, diarizeded_json_path = process_audio(request_id, data)
        additional_data = {
            "transcribed_json_path": diarizeded_json_path
        }
        service_connector.send_service_update(request_id, response, additional_data)

    except Exception as e:
        logger.critical("Error during llm Transcription: {}".format(e), exc_info=True)
        logger.critical(traceback.format_exc())

        if hasattr(e, 'stderr') and e.stderr:
            e = e.stderr
            logger.critical("Error during splitter: {}".format(e))

        service_connector.send_service_update(request_id, data, {}, e)


@app.get("/ping/")
async def health_check():
    return {"status": "ok"}


@app.post("/process/")
async def process_request(data: BasePayload, request: Request, background_tasks: BackgroundTasks):
    request_id = request.headers.get("X-Request-ID")
    logger.info("{} diarizer_after_llm api gets post request from request manager".format(request_id))

    background_tasks.add_task(call_diarizer_after_llm, request_id, data)
    return {"diarizer_after_llm api received request": request_id}


if __name__ == "__main__":
    logger.info(f"Starting package: {__package__}")
    uvicorn.run("{}.api:app".format(__package__), host="0.0.0.0", port=5015, reload=False)
    logger.info(f"Closing package: {__package__}")

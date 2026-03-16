import asyncio
import logging.handlers
import os
import traceback

import uvicorn
from fastapi import FastAPI, Request

from common.src import service_connector
from common.src.schemas import BasePayload
from emotion_detector.src import audio_segment_creator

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


def call_audio_cutter(request_id: str, data: BasePayload):
    try:
        modified_transcribed_json_path = audio_segment_creator.audio_cutter(request_id, data)

        additional_data = {
            "modified_transcribed_json_path": modified_transcribed_json_path
        }

        service_connector.send_service_update(request_id, data, additional_data)

    except Exception as e:
        logger.critical("Error during emotion stage: {}".format(e), exc_info=True)
        logger.critical(traceback.format_exc())

        if hasattr(e, 'stderr') and e.stderr:
            e = e.stderr
            logger.critical("Error during emotion stage: {}".format(e))

        service_connector.send_service_update(request_id, data, {}, e)


@app.get("/ping/")
async def health_check():
    return {"status": "ok"}


@app.post("/process/")
async def process_request(data: BasePayload, request: Request):
    request_id = request.headers.get("X-Request-ID")
    logger.info("{} Emotion api gets post request from request manager".format(request_id))

    asyncio.create_task(asyncio.to_thread(call_audio_cutter, request_id, data))
    return {"emotion_detector api received request": request_id}


if __name__ == "__main__":
    logger.info(f"Starting package: {__package__}")
    uvicorn.run("{}.api:app".format(__package__), host="0.0.0.0", port=5004, reload=False)
    logger.info(f"Closing package: {__package__}")

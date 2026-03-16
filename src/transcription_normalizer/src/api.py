import asyncio
import logging.handlers
import os
import traceback

import uvicorn
from fastapi import FastAPI, Request

from common.src import service_connector
from common.src.schemas import BasePayload
from transcription_normalizer.src.transcription_normalizer import transcription_divider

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


def to_call_transcription_normalizer(request_id: str, data: BasePayload):
    try:
        response, transcribed_normalized_json_data = transcription_divider(request_id, data)

        additional_data = {"transcribed_normalized_json_data": transcribed_normalized_json_data}

        service_connector.send_service_update(request_id, response, additional_data)

    except Exception as e:
        logger.critical("Error during translation: {}".format(e), exc_info=True)
        logger.critical(traceback.format_exc())
        service_connector.send_service_update(request_id, data, {}, e)


@app.get("/ping/")
async def health_check():
    return {"status": "ok"}


@app.post("/process/")
async def process_request(data: BasePayload, request: Request):
    request_id = request.headers.get("X-Request-ID")
    logger.info("{} Transcription normalizer api gets post request from request manager".format(request_id))

    asyncio.create_task(asyncio.to_thread(to_call_transcription_normalizer, request_id, data))

    logger.info("{} transcription normalizer container got editing request".format(request_id))


if __name__ == "__main__":
    logger.info(f"Starting package: {__package__}")
    uvicorn.run("{}.api:app".format(__package__), host="0.0.0.0", port=5013, reload=False)
    logger.info(f"Closing package: {__package__}")

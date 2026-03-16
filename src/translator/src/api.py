import asyncio
import logging.handlers
import os
import traceback
from typing import Union

import uvicorn
from fastapi import FastAPI, Request

from common.src import service_connector
from common.src.schemas import BasePayload, RegenTranslationWorkflowRequest
from translator.src.multi_lang_llm_retranslator import retranslate_monologues
from translator.src.multi_lang_llm_translator import llm_translator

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


# TODO: Should data be in some other format? maybe complete video process response?
def call_translate_whole_video(request_id: str, data: BasePayload):
    try:
        # TODO: This is not additional data its also the payload, need to fix this.
        response, additional_data = llm_translator(request_id, data)
        service_connector.send_service_update(request_id, response, additional_data)

    except Exception as e:
        logger.critical("Error during translation: {}".format(e), exc_info=True)
        logger.critical(traceback.format_exc())
        service_connector.send_service_update(request_id, data, {"differentiator": "whole_process"}, e)


def call_retranslate_monologues(request_id: str, data: RegenTranslationWorkflowRequest):
    try:
        response_data, additional_data = retranslate_monologues(request_id, data)
        service_connector.send_service_update(request_id, response_data, additional_data)

    except Exception as e:
        logger.critical("{} ReTranslation failed because {}".format(request_id, e), exc_info=True)
        logger.critical(traceback.format_exc())
        service_connector.send_service_update(request_id, data, {"differentiator": "re_translation"}, e)


@app.get("/ping/")
async def health_check():
    return {"status": "ok"}


@app.post("/process/")
async def process_request(data: Union[BasePayload, RegenTranslationWorkflowRequest], request: Request):
    request_id = request.headers.get("X-Request-ID")

    # TODO: use a better check maybe is instance of or type etc
    if hasattr(data, "modified_monologues"):
        asyncio.create_task(asyncio.to_thread(call_retranslate_monologues, request_id, data))
        return {"Translator api received re-translation request": request_id}

    else:
        asyncio.create_task(asyncio.to_thread(call_translate_whole_video, request_id, data))
        return {"Translator api received complete video process request": request_id}


if __name__ == "__main__":
    logger.info(f"Starting package: {__package__}")
    uvicorn.run("{}.api:app".format(__package__), host="0.0.0.0", port=5005, reload=False)
    logger.info(f"Closing package: {__package__}")

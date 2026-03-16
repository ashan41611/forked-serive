import logging.handlers
import os

import requests

from common.src.enums import RequestStatus
from common.src.request_error_formatter import FormattedException
from common.src.schemas import BasePayload, CallbackPayload

REQUEST_MANAGER_ADDRESS = os.path.expandvars(os.getenv("REQUEST_MANAGER_ADDRESS"))
LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)


def send_service_update(request_id: str, data: BasePayload, additional_data: dict, error: Exception = None):
    url = "{}/status/update/".format(REQUEST_MANAGER_ADDRESS)
    headers = {"Content-Type": "application/json", "X-Request-ID": request_id}

    callback_payload = CallbackPayload(data=data, status=RequestStatus.COMPLETED, additional_data=additional_data)

    if error:
        callback_payload.error = str(error)
        callback_payload.status = RequestStatus.FAILED

    try:
        response = requests.post(url, json=callback_payload.model_dump(), headers=headers)
        response.raise_for_status()

        logger.info(
            "{} Service update sent to request manager {} Response: {}".format(request_id, url, response.json()))

    except requests.exceptions.RequestException as e:
        formatted_exc = FormattedException(e)
        logger.fatal(
            "{} Exception sending service update to request manager {}: {}".format(request_id, url, str(formatted_exc)))

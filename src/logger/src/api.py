import logging
import traceback
from datetime import datetime
from logging.handlers import RotatingFileHandler
from urllib.parse import parse_qs

import pytz
import uvicorn
from fastapi import FastAPI, HTTPException, Request

app = FastAPI()

logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging.INFO)

log_file_path = "logger/src/dubbing.log"

# RotatingFileHandler to handle log rotation
file_handler = RotatingFileHandler(log_file_path, maxBytes=5 * 1024 * 1024, backupCount=10)
file_handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(file_handler)
logger.addHandler(logging.StreamHandler())


@app.get("/ping/")
async def health_check():
    return {"status": "ok"}


@app.post("/log")
async def log(data: Request):
    try:
        body = await data.body()
        decoded_body = body.decode("utf-8")
        parsed_data = parse_qs(decoded_body)

        logger.info(format_encoded_log(parsed_data))
        return {"status": "logged"}
    except Exception as e:
        logger.critical("Exception processing log request {}".format(e))
        logger.critical(traceback.format_exc())
        return HTTPException(status_code=400, detail={"error": "error parsing body."})


def format_encoded_log(parsed_data):
    created_timestamp = parsed_data.get("created")[0]
    timestamp = float(created_timestamp)
    dt = datetime.fromtimestamp(timestamp, pytz.utc)

    timezone_pk = pytz.timezone("Asia/Karachi")
    dt_pk = dt.astimezone(timezone_pk).strftime("%Y-%m-%d %H:%M:%S")

    # Extract other relevant data
    level_name = parsed_data.get("levelname", [""])[0]
    filename = parsed_data.get("filename", [""])[0]
    name = parsed_data.get("name", [""])[0]
    message = parsed_data.get("msg", [""])[0]

    # Create the formatted log entry
    formatted_log = "{0} [{1}] {2} {3}: {4}".format(dt_pk, level_name, filename, name, message)

    # Print the formatted log
    return formatted_log


if __name__ == "__main__":
    # TODO: Remove this port hardcoding in this and all other places, it should be read from the env file
    uvicorn.run("{}.api:app".format(__package__), host="0.0.0.0", port=5100, reload=False, access_log=False)

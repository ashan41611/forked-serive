import asyncio
import json
import logging.handlers
import os
import time
import traceback
import uuid
from threading import Thread
from typing import Union

# from media_monitoring_coordinator.src.directory_monitor import process_directory # Removed
import requests  # For sending request to request_manager
import uvicorn
from common.src import service_connector
from common.src.schemas import (
    BasePayload,
    CallbackPayload,
    VideoMetadata,
    VideoProcessWorkflowRequest,
)
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from kafka import KafkaConsumer  # Assuming kafka-python is used
from media_monitoring_coordinator.src import data_postprocessor, error_processor

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)

DATA_DIR = "/workspace/news_data/"  # This might be removed or repurposed if local streaming is still needed for other reasons
KAFKA_BROKER = os.getenv("KAFKA_BROKER_ADDRESS")
KAFKA_ALERT_TOPIC = os.getenv("KAFKA_ALERT_TOPIC")
KAFKA_GROUP_ID = os.getenv("KAFKA_GROUP_ID", "media_monitoring_coordinator_group")
POST_URL = f"{os.path.expandvars(os.getenv('REQUEST_MANAGER_ADDRESS'))}/workflows/transcription/"

app = FastAPI()


def call_post_processor(request_id: str, data: BasePayload):
    try:
        news_response_json_path = data_postprocessor.db_communicator(request_id, data)

        additional_data = {
            "news_response_json_path": news_response_json_path
        }

        service_connector.send_service_update(request_id, data, additional_data)

    except Exception as e:
        if hasattr(e, 'stderr') and e.stderr:
            e = e.stderr
        logger.critical("Error during db pushing: {}".format(e), exc_info=True)
        logger.critical(traceback.format_exc())
        service_connector.send_service_update(request_id, data, {}, e)


def video_streamer(path):
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            yield chunk


def create_stream_url(video_path: str) -> str:
    return f"{os.path.expandvars(os.getenv('MEDIA_MONITORING_COORDINATOR_ADDRESS'))}/stream/{video_path}"


def process_kafka_message(message: dict):
    try:
        # TODO this information could be part of the Kafka message

        video_fps = 30  # Placeholder, get from Kafka message

        stream_url = ""
        if message.get("source_type") == "video_local":
            # For local video files, we can use the local path directly
            # TODO how to ensure that video path in case of local same as mount
            video_path = message.get("video_name")
            stream_url = create_stream_url(video_path)
        elif message.get("source_type") == "video_s3":
            # For S3 videos, we need to create a URL that the request manager can access
            bucket_name = message.get("video_path")
            object_key = message.get("video_name")
            # video path was decided to contain bucket name only but getting both bucket and object name, keep as is for now
            stream_url = f"s3://{bucket_name}"

        video_id = message.get("video_id")
        uuid_obj = uuid.UUID(video_id)
        video_id_int = uuid_obj.int

        request_obj = VideoProcessWorkflowRequest(
            media_localization_metadata=VideoMetadata(
                organization_id=message.get("organization_id"),
                project_id=message.get("project_id"),
                project_name=message.get("project_name"),
                video_id=video_id_int,
                video_path=stream_url,
                video_fps=video_fps,  # Placeholder
                source_language=message.get("source_language"),
                base_language="",
                target_languages=[],
                character_limits={"ur": 50},
                source_start_time=message.get("source_start_time"),
                source_channel_id=message.get("source_channel_id"),
                source_channel_name=message.get("source_channel_name"),
                source_uri=message.get("video_path")
            )
        )

        payload = request_obj.model_dump()
        request_id = str(uuid.uuid4())
        headers = {
            "Content-Type": "application/json",
            "X-Request-ID": request_id
        }

        logger.info(f"Sending request to request manager for {message.get('video_name')} with ID {request_id}")
        response = requests.post(POST_URL, json=payload, headers=headers)
        logger.info(f"{request_id} Response from request manager: {response.status_code}")

    except Exception as e:
        if hasattr(e, 'stderr') and e.stderr:
            e = e.stderr
        logger.error(f"Error while processing Kafka message {message}: {e}", exc_info=True)


def kafka_consumer_loop():
    consumer = None
    while True:  # Keep trying to connect
        try:
            consumer = KafkaConsumer(
                KAFKA_ALERT_TOPIC,
                bootstrap_servers=KAFKA_BROKER,
                group_id=KAFKA_GROUP_ID,
                auto_offset_reset='latest',  # Or 'latest', depending on requirements
                value_deserializer=lambda m: json.loads(m.decode('utf-8'))
            )
            logger.info(f"Kafka consumer connected to {KAFKA_BROKER}, topic {KAFKA_ALERT_TOPIC}")
            for message in consumer:
                logger.info(f"Received message: {message.value}")
                process_kafka_message(message.value)
        except Exception as e:
            logger.error(f"Kafka consumer error: {e}", exc_info=True)
            if consumer:
                consumer.close()
            logger.info("Attempting to reconnect to Kafka in 30 seconds...")
            time.sleep(30)  # Wait before retrying


@app.on_event("startup")
def startup_event():
    # thread = Thread(target=process_directory_loop, daemon=True) # Removed
    kafka_thread = Thread(target=kafka_consumer_loop, daemon=True)
    kafka_thread.start()


@app.get("/stream/{video_path}")
async def stream_video(video_path: str):
    file_path = os.path.join(DATA_DIR, video_path)

    return StreamingResponse(video_streamer(file_path), media_type="video/mp4")


@app.get("/ping/")
async def health_check():
    return {"status": "ok"}


@app.post("/process/")
async def process_request(data: Union[BasePayload, CallbackPayload], request: Request):
    request_id = request.headers.get("X-Request-ID")

    if isinstance(data, BasePayload):
        logger.info("{} Db pusher api gets post request from request manager".format(request_id))
        asyncio.create_task(asyncio.to_thread(call_post_processor, request_id, data))
        return {"db pusher api received request": request_id}

    elif isinstance(data, CallbackPayload):
        if data.additional_data.get("request_type") == "status_update" and data.error is not None:
            news_error_report_json_file_path = error_processor.error_communicator(request_id, data)
            return {"status": f"Error report sent, json_path:{news_error_report_json_file_path}"}
        else:
            # full response, dont do anything
            return {}

    raise Exception("Invalid payload type: {}".format(type(data)))


if __name__ == "__main__":
    logger.info(f"Starting package: {__package__}")
    uvicorn.run("{}.api:app".format(__package__), host="0.0.0.0", port=5014, reload=False)
    logger.info(f"Closing package: {__package__}")

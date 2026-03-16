import logging.handlers
import os
import threading
import time
from datetime import timedelta
from typing import Dict, List, Optional

import requests
import uvicorn
from fastapi import FastAPI, Request
from sortedcontainers import SortedList

from common.src.enums import RequestStatus
from common.src.request_error_formatter import FormattedException
from common.src.schemas import BasePayload, CallbackPayload, RegenTranslationWorkflowRequest, \
    VideoProcessWorkflowRequest
from request_manager.src.services import Service, services_config

LOGGER_ADDRESS = os.path.expandvars(os.getenv("LOGGING_ADDRESS"))
LOGGER_LEVEL = os.getenv("LOGGING_LEVEL")
logging_level = getattr(logging, LOGGER_LEVEL, logging.INFO)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s",
                    handlers=[logging.handlers.HTTPHandler("{}".format(LOGGER_ADDRESS), "/log", "POST"),
                              logging.StreamHandler()])
# Create the logger
logger = logging.getLogger("dubbing.ai." + __package__ + "." + __name__)
logger.setLevel(logging_level)

BACKEND_ADDRESS = os.path.expandvars(os.getenv("BACKEND_ADDRESS"))
QUEUE_TIMEOUT_HOURS = int(os.getenv("QUEUE_TIMEOUT_HOURS", "2"))
MONITORING_INTERVAL_HOURS = int(os.getenv("MONITORING_INTERVAL_HOURS", "2"))
app = FastAPI()


class RequestInfo:
    def __init__(self, req_id: str, data: BasePayload, workflow: str):
        self.id: str = req_id
        self.data: BasePayload = data
        self.workflow: str = workflow
        self.current_service: Service = WORKFLOWS[workflow].services[0]
        self.status: RequestStatus = RequestStatus.QUEUED
        self.service_start_time: float = 0.0
        self.queue_entry_time: float = 0.0
        self.service_durations: Dict[Service, float] = {}
        self.creation_time: float = time.time()

    @property
    def total_duration(self) -> float:
        return sum(self.service_durations.values())

    def __lt__(self, other: 'RequestInfo') -> bool:
        return self.creation_time < other.creation_time

    def format_durations(self) -> dict:
        formatted_durations = {service.value: str(timedelta(seconds=duration))
                               for service, duration in self.service_durations.items()}
        return formatted_durations

    def to_json(self) -> dict:
        queue_duration = time.time() - self.queue_entry_time if self.queue_entry_time > 0 else 0
        return {
            "request_id": self.id,
            "payload": self.data.model_dump(),
            "workflow": self.workflow,
            "current_service": self.current_service.value,
            "status": self.status.value,
            "service_durations": self.format_durations(),
            "total_duration": str(timedelta(seconds=self.total_duration)),
            "queue_duration": str(timedelta(seconds=queue_duration))
        }

    def update_processing_time(self) -> None:
        service_duration = time.time() - self.service_start_time
        logger.info(
            "Time taken by request_id:{}, on {} service is {}".format(self.id, self.current_service, service_duration))
        self.service_durations[self.current_service] = service_duration

    def __str__(self) -> str:
        queue_duration = time.time() - self.queue_entry_time if self.queue_entry_time > 0 else 0
        return str({
            "request_id": self.id,
            "payload": self.data,
            "workflow": self.workflow,
            "current_service": self.current_service.value,
            "status": self.status.value,
            "service_durations": self.format_durations(),
            "total_duration": str(timedelta(seconds=self.total_duration)),
            "queue_duration": str(timedelta(seconds=queue_duration))
        })


class ServiceInfo:
    def __init__(self, name: Service):
        self.__name: Service = name
        self.__concurrency: int = services_config[self.__name].concurrency_limit
        self.__address: str = services_config[name].address
        self.__requests_in_processing: int = 0
        self.__queue: SortedList[RequestInfo] = SortedList()
        self.__lock: threading.RLock = threading.RLock()

    @staticmethod
    def __send_service_process_request(request_info: RequestInfo):
        logger.info("{} Sending request to {} service".format(request_info.id, request_info.current_service))
        request_info.status = RequestStatus.IN_PROGRESS
        request_info.service_start_time = time.time()

        # Send the JSON data as a POST request to the API endpoint
        url = "{}/process/".format(services_config[request_info.current_service].address)
        headers = {"Content-Type": "application/json", "X-Request-ID": request_info.id}
        try:
            response = requests.post(url, json=request_info.data.model_dump(), headers=headers)
            response.raise_for_status()

            logger.info(
                "{} Request sent to {} service at {}: Response {}".format(request_info.id, request_info.current_service,
                                                                          url, response.json()))

        except requests.exceptions.RequestException as e:
            formatted_exc = FormattedException(e)
            logger.fatal("{} Exception sending request to {} service at {}: {}".format(request_info.id,
                                                                                       request_info.current_service,
                                                                                       url, str(formatted_exc)))

    def enqueue_request(self, request_info: RequestInfo) -> None:
        """
        Attempt to process the request if concurrency allows.
        If busy, enqueue the request instead.
        """
        with self.__lock:
            request_info.queue_entry_time = time.time()
            self.__queue.add(request_info)
        self.__try_dequeue_request()

    def __try_dequeue_request(self) -> None:
        with self.__lock:
            if self.__requests_in_processing < self.__concurrency and len(self.__queue) > 0:
                # popping the oldest request from queue of this service, and sending it to same service
                logger.debug("Queue snapshot of {} is: {}".format(
                    self.__name.value, [request.to_json() for request in self.__queue]))
                self.__send_service_process_request(self.__queue.pop(0))
                self.__requests_in_processing += 1

    def on_getting_service_update(self) -> None:
        """
        Check if the service has just completed processing a request.
        This is used to determine if the service can take on a new request immediately.
        """
        with self.__lock:
            self.__requests_in_processing -= 1
            # TODO see if this needs to be called from outside the method
            self.__try_dequeue_request()

    def get_timed_out_requests(self, timeout_seconds: float) -> List[RequestInfo]:
        """
        Get requests that have been in queue longer than timeout_seconds.
        """
        current_time = time.time()
        timed_out_requests = []
        
        with self.__lock:
            for request in self.__queue:
                if current_time - request.queue_entry_time > timeout_seconds:
                    timed_out_requests.append(request)
        
        return timed_out_requests

    def remove_request_from_queue(self, request_info: RequestInfo) -> bool:
        """
        Remove a specific request from the queue.
        Returns True if request was found and removed, False otherwise.
        """
        with self.__lock:
            try:
                self.__queue.remove(request_info)
                return True
            except ValueError:
                return False


class Workflow:
    def __init__(self, name: str, services: List[Service], url: str):
        self.name: str = name
        self.services: List[Service] = services
        self.url: Optional[str] = url

    def get_next_service(self, current_service: Service) -> Optional[Service]:
        if current_service in self.services:
            index = self.services.index(current_service) + 1
            if index < len(self.services):
                return self.services[index]
        return None


WORKFLOWS: Dict[str, Workflow] = {
    "complete_process": Workflow("complete_process",
                                 [Service.SPLITTER, Service.VOICE_ACTIVITY_DETECTOR, Service.LLM_TRANSCRIBER,
                                  Service.TRANSCRIPTION_NORMALIZER, Service.EMOTION_DETECTOR, Service.TRANSLATOR,
                                  Service.DIARIZER_AFTER_LLM],
                                 "{}/core/video/update_status_ai_new/".format(BACKEND_ADDRESS)),

    "translation_edit": Workflow("translation_edit",
                                 [Service.RE_TRANSLATOR],
                                 "{}/core/video/update_status_ai_new/".format(BACKEND_ADDRESS)),

    "transcription_only": Workflow("transcription_only",
                                   [Service.SPLITTER, Service.VOICE_ACTIVITY_DETECTOR, Service.LLM_TRANSCRIBER,
                                    Service.MEDIA_MONITORING_COORDINATOR],
                                   "{}/process/".format(
                                       os.path.expandvars(os.getenv("MEDIA_MONITORING_COORDINATOR_ADDRESS"))))
}


class RequestManager:
    def __init__(self):
        self.app = app
        self.app.add_api_route("/workflows/complete-video-process/", self.process_complete_request, methods=["POST"])
        self.app.add_api_route("/workflows/transcription/",
                               self.process_transcription_request, methods=["POST"])
        self.app.add_api_route("/workflows/post-transcription-modification/",
                               self.process_edit_request, methods=["POST"])
        self.app.add_api_route("/status/update/", self.update_status, methods=["POST"])
        self.app.add_api_route("/status/{request_id}", self.get_status, methods=["GET"])
        self.app.add_api_route("/status/queue-length/", self.queue_length, methods=["GET"])
        self.app.add_api_route("/ping/", self.health_check, methods=["GET"])
        self.active_requests: Dict[str, RequestInfo] = {}  # Tracks all requests currently in system
        self.active_requests_lock: threading.RLock = threading.RLock()
        self.concurrency_manager: Dict[Service, ServiceInfo] = {
            service: ServiceInfo(name=service)
            for service in Service
        }
        self._start_queue_timeout_monitor()

    @staticmethod
    async def health_check():
        return {"status": "ok"}

    def process_complete_request(self, data: VideoProcessWorkflowRequest, request: Request):
        request_id = request.headers.get("X-Request-ID")
        logger.debug("Endpoint called: {} for request_id = {}".format(request.url.path, request_id))
        self.__enqueue_request(request_id, "complete_process", data)
        return {"request_id": request_id, "status": RequestStatus.QUEUED}

    def process_transcription_request(self, data: VideoProcessWorkflowRequest, request: Request):
        request_id = request.headers.get("X-Request-ID")
        logger.debug("Endpoint called: {} for request_id = {}".format(request.url.path, request_id))
        self.__enqueue_request(request_id, "transcription_only", data)
        return {"request_id": request_id, "status": RequestStatus.QUEUED}

    def process_edit_request(self, data: RegenTranslationWorkflowRequest, request: Request):
        request_id = request.headers.get("X-Request-ID")
        logger.debug("Endpoint called: {} for request_id = {}".format(request.url.path, request_id))
        self.__enqueue_request(request_id, "translation_edit", data)
        return {"request_id": request_id, "status": RequestStatus.QUEUED}

    def __enqueue_request(self, request_id: str, workflow: str, data) -> None:
        logger.info(
            "Request id {}. Starting workflow {}, org_id: {}, project_id: {}, project_name: {}, video_id: {}, video_path: {}"
            .format(request_id, workflow, data.media_localization_metadata.organization_id,
                    data.media_localization_metadata.project_id, data.media_localization_metadata.project_name,
                    data.media_localization_metadata.video_id, data.media_localization_metadata.video_path))

        if workflow not in WORKFLOWS:
            raise Exception("Invalid workflow: {}".format(workflow))

        request_info = RequestInfo(request_id, data, workflow)
        with self.active_requests_lock:
            self.active_requests[request_id] = request_info
        self.concurrency_manager[request_info.current_service].enqueue_request(request_info)

    def update_status(self, data: CallbackPayload, request: Request) -> dict:
        request_id = request.headers.get("X-Request-ID")

        with self.active_requests_lock:
            request_info = self.active_requests.get(request_id, None)
            if not request_info:
                logger.warning("Unable to decrement Forcefully. This should not have happened.")
                return {"error": "Invalid request ID"}

        logger.info("Processing update status request. request_id:{}, from service:{}".format(
            request_id, request_info.current_service))
        logger.debug("Data:{}".format(data.model_dump()))

        self.concurrency_manager[request_info.current_service].on_getting_service_update()

        request_info.status = RequestStatus(data.status)
        request_info.update_processing_time()

        self.__send_service_status_update_request(request_info, data)

        if request_info.status == RequestStatus.FAILED:
            with self.active_requests_lock:
                self.active_requests.pop(request_info.id)
            return {"status": "request marked as failed"}

        workflow = WORKFLOWS[request_info.workflow]
        next_service = workflow.get_next_service(request_info.current_service)

        if next_service:
            request_info.current_service = next_service
            self.concurrency_manager[request_info.current_service].enqueue_request(request_info)
        else:
            request_info.status = RequestStatus.COMPLETED
            with self.active_requests_lock:
                self.active_requests.pop(request_info.id)
            logger.info("Request {} completed. Request_info {}".format(request_info.id, request_info))

            self.__send_workflow_completed_request(request_info, data)

        return {"status": "update received, proceeding to next service"}

    async def get_status(self, request_id, request: Request):
        current_request_id = request.headers.get("X-Request-ID")
        logger.info(f"{current_request_id} Getting request status for request id {request_id}.")

        with self.active_requests_lock:
            if request_id == "*":
                return self.active_requests.copy()

            request_info = self.active_requests.get(request_id)
            if not request_info:
                return {"error": "Invalid request Id"}

        return request_info.to_json()

    async def queue_length(self):
        logger.info("Processing get queue length request.")
        with self.active_requests_lock:
            return {"queue_length": len(self.active_requests)}

    @staticmethod
    def __send_workflow_completed_request(request_info: RequestInfo, data: CallbackPayload):
        """
        Send workflow complete request to web backend server
        TODO: check if we can use service update request instead of this
        """
        # Send back progress report to back end
        logger.info("{} Sending workflow completed request.".format(request_info.id))
        url = WORKFLOWS[request_info.workflow].url
        headers = {"Content-Type": "application/json", "X-Request-ID": request_info.id}

        if request_info.workflow == "complete_process":
            data.additional_data["request_type"] = "complete_process"
        elif request_info.workflow == "translation_edit":
            data.additional_data["request_type"] = "edit_sentence"
        data.additional_data["service"] = request_info.current_service.value

        logger.debug("Workflow complete request :{}".format(data.model_dump()))

        try:
            response = requests.post(url, json=data.model_dump(), headers=headers, verify=False)
            response.raise_for_status()

            logger.info(
                "{} Workflow complete request sent to Backend. Response: {}".format(request_info.id, response.json()))

        except requests.exceptions.RequestException as e:
            formatted_exc = FormattedException(e)
            logger.fatal(
                "{} Exception sending workflow complete request: {}".format(request_info.id, str(formatted_exc)))

    def _start_queue_timeout_monitor(self) -> None:
        """
        Start background thread to monitor queue timeouts every 2 hours.
        """
        def monitor_queues():
            while True:
                try:
                    time.sleep(MONITORING_INTERVAL_HOURS * 3600)  # Convert hours to seconds
                    self._check_queue_timeouts()
                except Exception as e:
                    formatted_exc = FormattedException(e)
                    logger.error("Error in queue timeout monitor: {}".format(str(formatted_exc)))
        
        monitor_thread = threading.Thread(target=monitor_queues, daemon=True)
        monitor_thread.start()
        logger.info("Queue timeout monitor started. Checking every {} hours for requests older than {} hours"
                   .format(MONITORING_INTERVAL_HOURS, QUEUE_TIMEOUT_HOURS))

    def _check_queue_timeouts(self) -> None:
        """
        Check all service queues for timed-out requests and handle them.
        """
        timeout_seconds = QUEUE_TIMEOUT_HOURS * 3600  # Convert hours to seconds
        total_timed_out = 0
        
        logger.info("Starting queue timeout check for requests older than {} hours".format(QUEUE_TIMEOUT_HOURS))
        
        for service, service_info in self.concurrency_manager.items():
            timed_out_requests = service_info.get_timed_out_requests(timeout_seconds)
            
            if timed_out_requests:
                logger.warning("Found {} timed-out requests in {} service queue"
                             .format(len(timed_out_requests), service.value))
                
                for request_info in timed_out_requests:
                    self._handle_queue_timeout(request_info)
                    total_timed_out += 1
        
        if total_timed_out > 0:
            logger.warning("Processed {} total timed-out requests across all service queues".format(total_timed_out))
        else:
            logger.info("No timed-out requests found in any service queues")

    def _handle_queue_timeout(self, request_info: RequestInfo) -> None:
        """
        Handle a request that has timed out in queue.
        Remove from queue, mark as failed, and send failure notification to backend.
        """
        logger.error("Request {} timed out after {} hours in {} service queue"
                    .format(request_info.id, QUEUE_TIMEOUT_HOURS, request_info.current_service.value))
        
        # Remove from service queue
        service_info = self.concurrency_manager[request_info.current_service]
        if service_info.remove_request_from_queue(request_info):
            # Remove from active requests
            with self.active_requests_lock:
                self.active_requests.pop(request_info.id)

            # Create timeout error message
            timeout_error = "Request timed out after {} hours in {} service queue".format(
                QUEUE_TIMEOUT_HOURS, request_info.current_service.value)
            
            # Create callback payload for timeout failure
            callback_data = CallbackPayload(
                data=request_info.data,
                status=RequestStatus.FAILED,
                additional_data={"timeout": True, "service": request_info.current_service.value},
                error=timeout_error
            )
            
            # Send failure notification to backend
            self.__send_service_status_update_request(request_info, callback_data)
            
            logger.info("Request {} marked as failed due to queue timeout".format(request_info.id))
        else:
            logger.warning("Failed to remove timed-out request {} from {} service queue"
                          .format(request_info.id, request_info.current_service.value))

    @staticmethod
    def __send_service_status_update_request(request_info: RequestInfo, data: CallbackPayload):
        """
        Send service status update to web backend server
        """
        logger.info("{} Sending {} service status update".format(request_info.id, request_info.current_service))

        # Send back progress report to back end
        url = WORKFLOWS[request_info.workflow].url
        headers = {"Content-Type": "application/json", "X-Request-ID": request_info.id}

        data.additional_data["request_type"] = "status_update"
        data.additional_data["service"] = request_info.current_service.value

        logger.debug("Request data :{}".format(data.model_dump()))

        try:
            response = requests.post(url, json=data.model_dump(), headers=headers, verify=False)
            response.raise_for_status()

            logger.info(
                "{} {}, Status update request sent to Backend. Response: {}".format(request_info.id, data.status,
                                                                                    response.json()))

        except requests.exceptions.RequestException as e:
            formatted_exc = FormattedException(e)
            logger.error("{} Exception sending status update to Backend {} {}".format(request_info.id, data.status,
                                                                                      str(formatted_exc)))


request_manager = RequestManager()

if __name__ == "__main__":
    logger.info(f"Starting package: {__package__}")
    uvicorn.run("{}.request_manager_api:app".format(__package__), host="0.0.0.0", port=8010, reload=False)
    logger.info(f"Closing package: {__package__}")

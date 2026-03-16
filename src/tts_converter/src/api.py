import subprocess

import uvicorn
from fastapi import FastAPI, Request

from common.src import service_connector
from common.src.schemas import BasePayload

app = FastAPI()


# Create a POST endpoint to receive JSON data
@app.post("/process/")
async def process_request(data: BasePayload, request: Request):
    request_id = request.headers.get("X-Request-ID")
    result = subprocess.run(
        ["python3", "/workspace/frog_main_xttsv2.py", "--organization_id", data.organization_id, "--project_id",
         data.project_id, "--video_name", data.video_name, "--video_id", data.video_id, "--video_extension",
         data.video_extension, "--source_language", data.source_language, "--target_languages", data.target_languages,
         "--request_id", request_id])

    if result.returncode != 0:
        additional_data = {"return_code": result.returncode}
        service_connector.send_service_update(request_id, data, additional_data,
                                              Exception("Unknown error in text to speech"))


if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=5007, reload=False)

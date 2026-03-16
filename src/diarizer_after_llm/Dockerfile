FROM python:3.10.12-bullseye

RUN apt-get -y update && \
    apt-get install -y python3 python3-pip ffmpeg curl && \
    pip install --upgrade pip

COPY .netrc /root/.netrc
RUN chmod 600 /root/.netrc

COPY vertex_credentials.json /root/vertex_credentials.json

WORKDIR /workspace

RUN mkdir -p /workspace/diarizer_after_llm_data /workspace/shared

COPY diarizer_after_llm/ /workspace/diarizer_after_llm/
COPY common/ /workspace/common/

RUN pip install -r diarizer_after_llm/requirements.txt

# Expose port
EXPOSE 5015

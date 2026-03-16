FROM python:3.10.12-bullseye

RUN apt-get -y update && \
    apt-get install -y python3 python3-pip ffmpeg curl && \
    pip install --upgrade pip

COPY .netrc /root/.netrc
RUN chmod 600 /root/.netrc

COPY vertex_credentials.json /root/vertex_credentials.json

WORKDIR /workspace

RUN mkdir -p /workspace/llm_transcriber_data /workspace/shared

COPY llm_transcriber/ /workspace/llm_transcriber/
COPY common/ /workspace/common/

RUN pip install -r llm_transcriber/requirements.txt

# Expose port
EXPOSE 5012

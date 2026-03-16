FROM python:3.10.12-bullseye

RUN apt-get -y update && \
    apt-get install -y python3-pip curl && \
    pip install --upgrade pip

WORKDIR /workspace

COPY logger/ /workspace/logger/
COPY common/ /workspace/common/

RUN mkdir -p /workspace/shared && pip install -r logger/requirements.txt

# Expose port
EXPOSE 5011
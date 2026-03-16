FROM python:3.10.12-bullseye

RUN apt-get -y update && \
    apt-get install -y python3 python3-pip curl && \
    pip install --upgrade pip

COPY .netrc /root/.netrc
RUN chmod 600 /root/.netrc    

WORKDIR /workspace
RUN mkdir -p /workspace/transcription_normalizer_data /workspace/shared

COPY common/ /workspace/common/
COPY transcription_normalizer/ /workspace/transcription_normalizer/

RUN pip install -r transcription_normalizer/requirements.txt

# Expose port
EXPOSE 5013

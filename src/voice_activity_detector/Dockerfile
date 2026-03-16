FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

RUN apt-get -y update && \
    apt-get install -y python3 python3-pip ffmpeg curl && \
    pip install --upgrade pip

COPY .netrc /root/.netrc
RUN chmod 600 /root/.netrc
    
WORKDIR /workspace

RUN mkdir -p /workspace/voice_activity_detector_data /workspace/shared

COPY common/ /workspace/common/
COPY voice_activity_detector/ /workspace/voice_activity_detector/

RUN pip install -r voice_activity_detector/requirements.txt

# Expose port
EXPOSE 5002
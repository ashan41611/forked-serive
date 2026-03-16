FROM python:3.10.12-bullseye

RUN apt-get -y update && \
    apt-get install -y python3 python3-pip ffmpeg curl && \
    pip install --upgrade pip

COPY .netrc /root/.netrc
RUN chmod 600 /root/.netrc
    
WORKDIR /workspace

RUN mkdir -p /workspace/media_monitoring_coordinator_data /workspace/shared /workspace/news_data

COPY common/ /workspace/common/
COPY media_monitoring_coordinator/ /workspace/media_monitoring_coordinator/

RUN pip install -r media_monitoring_coordinator/requirements.txt

# Expose port
EXPOSE 5014

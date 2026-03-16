FROM python:3.10.12-bullseye

WORKDIR /workspace
COPY ./src /workspace
COPY requirements.txt /workspace
COPY .netrc /root/.netrc

RUN chmod 600 /root/.netrc
RUN apt-get -y update && \
    apt-get install -y python3 python3-pip ffmpeg && \
    pip install --upgrade pip
RUN mkdir -p /workspace/store /workspace/mount && pip install -r requirements.txt

# Expose port
EXPOSE 5008

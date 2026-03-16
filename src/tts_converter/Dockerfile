FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

WORKDIR /workspace
COPY ./src /workspace
COPY requirements.txt /workspace
COPY .netrc /root/.netrc

RUN chmod 600 /root/.netrc
RUN apt-get -y update && \
    apt-get install -y python3 python3-pip ffmpeg sed && \
    pip install --upgrade pip
RUN mkdir -p /workspace/store /workspace/mount && pip install -r requirements.txt

# Replace the specific lines in the file using sed
RUN sed -i 's/answer = input(" | | > ")/answer = "y"/' /usr/local/lib/python3.10/dist-packages/TTS/utils/manage.py

# Expose port
EXPOSE 5007

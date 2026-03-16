FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

RUN apt-get -y update && \
    apt-get install -y python3 python3-pip ffmpeg wget && \
    pip install --upgrade pip
RUN mkdir -p /root/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3
RUN wget -O /root/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/config.json https://huggingface.co/Systran/faster-whisper-large-v3/resolve/main/config.json
RUN wget -O /root/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/preprocessor_config.json https://huggingface.co/Systran/faster-whisper-large-v3/resolve/main/preprocessor_config.json
RUN wget -O /root/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/tokenizer.json https://huggingface.co/Systran/faster-whisper-large-v3/resolve/main/tokenizer.json
RUN wget -O /root/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/vocabulary.json https://huggingface.co/Systran/faster-whisper-large-v3/resolve/main/vocabulary.json
RUN wget -O /root/.cache/huggingface/hub/models--Systran--faster-whisper-large-v3/model.bin https://huggingface.co/Systran/faster-whisper-large-v3/resolve/main/model.bin

COPY .netrc /root/.netrc
RUN chmod 600 /root/.netrc

WORKDIR /workspace

RUN mkdir -p /workspace/transcriber_data /workspace/shared

COPY transcriber/ /workspace/transcriber/
COPY common/ /workspace/common/

RUN pip install -r transcriber/requirements.txt

# Expose port
EXPOSE 5003

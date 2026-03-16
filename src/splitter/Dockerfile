FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

RUN apt-get -y update && \
    apt-get install -y python3 python3-pip ffmpeg wget curl && \
    pip install --upgrade pip
RUN mkdir -p /root/.cache/torch/hub/checkpoints
RUN wget -O /root/.cache/torch/hub/checkpoints/955717e8-8726e21a.th https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th

COPY .netrc /root/.netrc
RUN chmod 600 /root/.netrc

WORKDIR /workspace

RUN mkdir -p /workspace/splitter_data /workspace/shared

COPY splitter/ /workspace/splitter/
COPY common/ /workspace/common/

RUN pip install -r splitter/requirements.txt

# Expose port
EXPOSE 5001

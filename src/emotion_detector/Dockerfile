FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

RUN apt-get -y update && \
    apt-get install -y python3 python3-pip ffmpeg wget curl && \
    pip install --upgrade pip
RUN mkdir -p /root/.cache/modelscope/hub/iic/emotion2vec_plus_seed
RUN wget -O /root/.cache/modelscope/hub/iic/emotion2vec_plus_seed/model.pt https://huggingface.co/emotion2vec/emotion2vec_plus_seed/resolve/main/model.pt
RUN wget -O /root/.cache/modelscope/hub/iic/emotion2vec_plus_seed/configuration.json https://huggingface.co/emotion2vec/emotion2vec_plus_seed/resolve/main/configuration.json
RUN wget -O /root/.cache/modelscope/hub/iic/emotion2vec_plus_seed/config.yaml https://huggingface.co/emotion2vec/emotion2vec_plus_seed/resolve/main/config.yaml
RUN wget -O /root/.cache/modelscope/hub/iic/emotion2vec_plus_seed/tokens.txt https://huggingface.co/emotion2vec/emotion2vec_plus_seed/resolve/main/tokens.txt

COPY .netrc /root/.netrc
RUN chmod 600 /root/.netrc

WORKDIR /workspace
RUN mkdir -p /workspace/emotion_detector_data /workspace/shared

COPY common/ /workspace/common/
COPY emotion_detector/ /workspace/emotion_detector/

RUN pip install -r emotion_detector/requirements.txt

# Expose port
EXPOSE 5005

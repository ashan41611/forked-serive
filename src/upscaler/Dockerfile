FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

WORKDIR /workspace
COPY requirements.txt /workspace
COPY .netrc /root/.netrc

RUN chmod 600 /root/.netrc

RUN apt-get -y update && apt-get install -y python3 \
    python3-pip git sed ffmpeg wget && \
    pip install --upgrade pip

RUN mkdir -p /workspace/store /workspace/mount /workspace/app && pip install -r requirements.txt

# Clone the repository
RUN git clone https://github.com/TencentARC/GFPGAN.git /workspace/GFPGAN

# Get weights
RUN wget -O /workspace/GFPGAN/gfpgan/weights/detection_Resnet50_Final.pth "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth" && \
    wget -O /workspace/GFPGAN/gfpgan/weights/parsing_parsenet.pth "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth" && \
    wget -O /workspace/GFPGAN/gfpgan/weights/GFPGANv1.3.pth "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth"

# Expose port
EXPOSE 5010

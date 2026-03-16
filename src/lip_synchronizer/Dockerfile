FROM pytorch/pytorch:1.1.0-cuda10.0-cudnn7.5-devel

WORKDIR /workspace
COPY requirements.txt /workspace
COPY .netrc /root/.netrc

RUN chmod 600 /root/.netrc

RUN apt-get -y update && apt-get install -y git sed \
    libglib2.0-0 libsm6 libxrender1 libxext6 \
    libsndfile1 ffmpeg && \
    pip install --upgrade pip

RUN mkdir -p /workspace/store /workspace/mount /workspace/app && pip install -r requirements.txt

# Clone the Wav2Lip repository
RUN git clone https://github.com/Rudrabha/Wav2Lip.git /workspace/Wav2Lip

# Copy the wav2lip_gan.pth file to the container
COPY wav2lip_gan.pth /workspace/Wav2Lip/checkpoints/

# Replace 'temp/result.avi' with '/workspace/Wav2Lip/temp/result.avi' in inference.py
RUN sed -i 's|temp/result.avi|/workspace/Wav2Lip/temp/result.avi|' /workspace/Wav2Lip/inference.py

RUN sed -i '89,92c\last_valid_image = None\n\
for idx, (rect, image) in enumerate(zip(predictions, images)):\n\t\
if rect is None:\n\t\t\
if last_valid_image is None:\n\t\t\t\
# Search forward for the first image with a face\n\t\t\t\
for forward_idx in range(idx + 1, len(predictions)):\n\t\t\t\t\
if predictions[forward_idx] is not None:\n\t\t\t\t\t\
print(f'\''No face detected in image at index {idx}. Replacing with the image at index {forward_idx} where a face was detected.'\'' )\n\t\t\t\t\t\
last_valid_image = images[forward_idx]\n\t\t\t\t\t\
last_valid_rect = predictions[forward_idx]\n\t\t\t\t\t\
image = last_valid_image\n\t\t\t\t\t\
rect = last_valid_rect\n\t\t\t\t\t\
break\n\t\t\t\
if last_valid_image is None:\n\t\t\t\t\
print(f'\''No face detected in image at index {idx} and no subsequent image with a face found. Skipping this image.'\'' )\n\t\t\t\t\
continue  # Skip if no valid image was found in subsequent images\n\t\t\
else:\n\t\t\t\
print(f'\''No face detected in image at index {idx}. Replacing with the last valid image where a face was detected.'\'' )\n\t\t\t\
image = last_valid_image\n\t\t\t\
rect = last_valid_rect\n\t\
else:\n\t\t\
last_valid_image = image  # Update last valid image when a face is detected\n\t\t\
last_valid_rect = rect' /workspace/Wav2Lip/inference.py

RUN sed -i 's|temp/result.avi|/workspace/Wav2Lip/temp/result.avi|g' /workspace/Wav2Lip/inference.py

# Expose port
EXPOSE 5009

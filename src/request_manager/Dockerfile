FROM python:3.10.12-bullseye

RUN apt-get -y update && \
    apt-get install -y python3 python3-pip curl && \
    pip install --upgrade pip

COPY .netrc /root/.netrc
RUN chmod 600 /root/.netrc

WORKDIR /workspace

COPY request_manager/ /workspace/request_manager/
COPY common/ /workspace/common/

RUN mkdir -p /workspace/shared
RUN pip install -r request_manager/requirements.txt

# Expose port
EXPOSE 8010

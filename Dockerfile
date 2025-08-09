# Use iterativeai/cml:0-dvc2-base1-gpu as base image
FROM iterativeai/cml:0-dvc2-base1-gpu

# Install Python 3.9
RUN apt-get update && apt-get install -y \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update \
    && apt-get install -y jq \
    && apt-get install -y python3.9 \
    && apt-get install -y python3.9-distutils \
    && apt-get install -y python3.9-venv \
    && rm -rf /var/lib/apt/lists/*

# Make Python 3.9 the default version
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.9 1

COPY requirements.txt /tmp/requirements.txt

RUN pip3 install -r /tmp/requirements.txt

# Verify that Python 3.9 is installed
RUN python3 --version
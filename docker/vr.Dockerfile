FROM ros:humble

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH="/root/miniconda3/bin:${PATH}"
ARG PATH="/root/miniconda3/bin:${PATH}"
ARG COUNTRY="US"
ARG STATE="CA"
ARG LOCALITY="San Francisco"
ARG ORGANIZATION="University of California, Berkeley"
ARG ORGANIZATION_UNIT="BAIR"
ARG COMMON_NAME="Owen Burns"

RUN apt update && apt install -y \
    git \
    build-essential \
    cmake \
    python3-pip \
    python3-colcon-common-extensions \
    libpcl-dev ros-humble-pcl-conversions ros-humble-pcl-ros \
    ros-humble-foxglove-bridge \
    ros-humble-realsense2-camera \
    ros-humble-realsense2-description \
    ros-humble-rtabmap-ros \
    ros-humble-rtabmap-msgs \
    ros-humble-image-transport \
    ros-humble-compressed-image-transport \
    ros-humble-depth-image-proc \
    ros-humble-robot-state-publisher \
    ros-humble-joint-state-publisher \
    ros-humble-xacro \
    ros-humble-tf2-ros \
    ros-humble-octomap-server \
    ros-humble-octomap-msgs \
    libportaudio2 \
    usbutils \
    v4l-utils \
    libturbojpeg-dev \
    && rm -rf /var/lib/apt/lists/*

# System python deps for ROS agent nodes (Python 3.10)
RUN /usr/bin/python3 -m pip install --no-cache-dir \
    openai \
    google-genai \
    sounddevice \
    opencv-python \
    aiohttp \
    numpy \
    pyzmq \
    onnxruntime

# LiDAR SDK
RUN git clone https://github.com/Livox-SDK/Livox-SDK2.git /Livox-SDK2 && \
    cd /Livox-SDK2 && \
    mkdir build && \
    cd build && \
    cmake .. && \
    make -j && \
    make install && \
    ldconfig
    
RUN apt update && apt install -y wget

# miniconda setup
RUN mkdir -p ~/miniconda3 && \
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-aarch64.sh -O ~/miniconda3/miniconda.sh && \
    bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3 && \
    rm ~/miniconda3/miniconda.sh
RUN . ~/miniconda3/bin/activate
RUN conda init --all && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    conda create -y -n g1-agent python=3.12 && \
    ~/miniconda3/envs/g1-agent/bin/pip install openai && \
    conda create -y -n tv python=3.10 pip pinocchio=3.1.0 numpy=1.26.4 'vuer[all]' 'params-proto<3' -c conda-forge && \
    conda create -y -n teleimager python=3.10 aiohttp aiortc psutil pupil-labs-uvc pyrealsense2

# install unitree sdk
RUN git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x /cyclonedds && \
    cd /cyclonedds && \
    mkdir build install && \
    cd build && \
    cmake .. -DCMAKE_INSTALL_PREFIX=../install && \
    cmake --build . --target install

RUN git clone https://github.com/unitreerobotics/unitree_sdk2_python.git /unitree_sdk2_python && \
    cd /unitree_sdk2_python && \
    export CYCLONEDDS_HOME=/cyclonedds/install && \
    ~/miniconda3/envs/g1-agent/bin/pip install -e . && \
    ~/miniconda3/envs/tv/bin/pip install -e .

# install custom lerobot with dex3 support
RUN git clone https://github.com/owenonline/lerobot.git /lerobot && \
    cd /lerobot && \
    ~/miniconda3/bin/conda install -y -n g1-agent -c conda-forge "pinocchio>=3.0.0,<4.0.0" && \
    ~/miniconda3/envs/g1-agent/bin/python -m pip install -e '.[unitree_g1]'

# nlopt has no aarch64 wheel, so build from source with access to conda env's numpy
RUN apt-get update && apt-get install -y swig && rm -rf /var/lib/apt/lists/* && \
    ~/miniconda3/envs/tv/bin/pip install --no-build-isolation nlopt

# XR Teleop stuff
RUN git clone https://github.com/owenonline/xr_teleoperate.git /xr_teleoperate && \
    cd /xr_teleoperate && \
    git checkout 7cd188c1657ad4df97cfcd44e9f35bac937f7f2b && \
    git submodule update --init --depth 1 && \
    cd teleop/televuer && \
    ~/miniconda3/envs/tv/bin/python -m pip install -e . && \
    cd teleop/teleimager && \
    ~/miniconda3/envs/tv/bin/python -m pip install -e . && \
    openssl req -x509 -nodes -days 365 -newkey rsa:2048 -keyout key.pem -out cert.pem -subj "/CN=${COUNTRY}/ST=${STATE}/L=${LOCALITY}/O=${ORGANIZATION}/OU=${ORGANIZATION_UNIT}/CN=${COMMON_NAME}" && \
    cd ../robot_control/dex-retargeting/ && \
    ~/miniconda3/envs/tv/bin/python -m pip install -e . && \
    cd ../../../ && \
    ~/miniconda3/envs/tv/bin/python -m pip install -r requirements.txt

# Install teleimager
RUN git clone https://github.com/owenonline/teleimager.git /teleimager && \
    cd /teleimager && \
    ~/miniconda3/envs/teleimager/bin/python -m pip install -e .
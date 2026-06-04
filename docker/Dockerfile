FROM ros:humble

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH="/root/miniconda3/bin:${PATH}"
ARG PATH="/root/miniconda3/bin:${PATH}"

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
    ~/miniconda3/envs/g1-agent/bin/pip install openai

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
    ~/miniconda3/envs/g1-agent/bin/pip install -e .

# install custom lerobot with dex3 support
RUN git clone https://github.com/owenonline/lerobot.git /lerobot && \
    cd /lerobot && \
    ~/miniconda3/bin/conda install -y -n g1-agent -c conda-forge "pinocchio>=3.0.0,<4.0.0" && \
    ~/miniconda3/envs/g1-agent/bin/python -m pip install -e '.[unitree_g1]'
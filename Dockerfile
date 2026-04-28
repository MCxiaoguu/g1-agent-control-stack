FROM ros:humble

ENV DEBIAN_FRONTEND=noninteractive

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
    pyzmq

# LiDAR SDK
RUN git clone https://github.com/Livox-SDK/Livox-SDK2.git /Livox-SDK2 && \
    cd /Livox-SDK2 && \
    mkdir build && \
    cd build && \
    cmake .. && \
    make -j && \
    make install && \
    ldconfig

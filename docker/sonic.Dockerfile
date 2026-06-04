# Unified Multi-architecture Engram Agent Development Environment
# Based on NVIDIA CUDA official image
# Supports: x86_64, ARM64, Jetson (auto-detected by install scripts)
# Uses project install scripts for consistency with bare-metal installations
#
# Build args:
#   CUDA_VERSION=12.4.1 (default for all platforms including Jetson)
#
# Supported platforms:
#   - x86_64 with CUDA 12.4.1
#   - ARM64 with CUDA 12.4.1
#   - Jetson with CUDA 12.6 host (runs 12.4.1 container - forward compatible)
#
# Note: Official nvidia/cuda images are already multi-arch (x86_64 + arm64)
#
ARG CUDA_VERSION=12.4.1
ARG CUDA_BASE_IMAGE=nvidia/cuda
ARG SYSTEM_TYPE=generic
FROM ${CUDA_BASE_IMAGE}:${CUDA_VERSION}-devel-ubuntu22.04

# Prevent interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Display build information
ARG CUDA_VERSION
RUN echo "======================================" && \
    echo "Engram Agent Unified Container" && \
    echo "Architecture: $(uname -m)" && \
    echo "CUDA Version: ${CUDA_VERSION}" && \
    echo "Base: Ubuntu 22.04 with NVIDIA CUDA" && \
    echo "Jetson detection: Automatic via install scripts" && \
    echo "======================================" && \
    echo ""

# Set timezone and install minimal prerequisites for running install scripts
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && \
    echo $TZ > /etc/timezone && \
    apt-get update && apt-get install -y \
    sudo \
    curl \
    wget \
    lsb-release \
    software-properties-common \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

# Copy install scripts
COPY scripts/setup/install_system_deps.sh /tmp/
COPY scripts/setup/install_ros2_humble.sh /tmp/

# Run install scripts (same as bare-metal installation)
# Note: install_system_deps.sh auto-detects Jetson and installs appropriate packages
RUN chmod +x /tmp/install_system_deps.sh /tmp/install_ros2_humble.sh && \
    echo "📦 Running install_system_deps.sh (with auto Jetson detection)..." && \
    DEBIAN_FRONTEND=noninteractive /tmp/install_system_deps.sh && \
    echo "🤖 Running install_ros2_humble.sh..." && \
    DEBIAN_FRONTEND=noninteractive /tmp/install_ros2_humble.sh && \
    rm /tmp/install_system_deps.sh /tmp/install_ros2_humble.sh

# --- TensorRT (baked in at build time, arch-specific) ---
# x86_64: TensorRT-10.13.0.35.Linux.x86_64-gnu.cuda-12.9.tar.gz
# arm64:  TensorRT-10.7.0.23.l4t.aarch64-gnu.cuda-12.6.tar.gz
# Both tarballs must be present in the build context (repo root).
# Only the matching architecture's tarball is extracted.
COPY TensorRT-10.13.0.35.Linux.x86_64-gnu.cuda-12.9.tar.gz /tmp/
COPY TensorRT-10.7.0.23.l4t.aarch64-gnu.cuda-12.6.tar.gz /tmp/
RUN if [ "$(uname -m)" = "x86_64" ]; then \
        echo "📦 Installing TensorRT 10.13 for x86_64..." && \
        tar -xzf /tmp/TensorRT-10.13.0.35.Linux.x86_64-gnu.cuda-12.9.tar.gz -C /opt && \
        mv /opt/TensorRT-10.13.0.35 /opt/TensorRT; \
    else \
        echo "📦 Installing TensorRT 10.7 for ARM64/L4T..." && \
        tar -xzf /tmp/TensorRT-10.7.0.23.l4t.aarch64-gnu.cuda-12.6.tar.gz -C /opt && \
        mv /opt/TensorRT-10.7.0.23 /opt/TensorRT; \
    fi && \
    rm -f /tmp/TensorRT-*.tar.gz && \
    echo "✅ TensorRT installed to /opt/TensorRT"

# Set up CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda
ENV CUDAToolkit_ROOT=/usr/local/cuda
ENV PATH=$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

# Set up TensorRT environment
ENV TensorRT_ROOT=/opt/TensorRT
ENV LD_LIBRARY_PATH=$TensorRT_ROOT/lib:$LD_LIBRARY_PATH

# Set up ONNX Runtime environment
ENV onnxruntime_DIR=/opt/onnxruntime/lib/cmake/onnxruntime
ENV LD_LIBRARY_PATH=/opt/onnxruntime/lib:$LD_LIBRARY_PATH

# --- GEAR-SONIC deploy: clone, build with CMake, keep only binary + runtime data ---
RUN echo "🔧 Cloning GR00T-WholeBodyControl..." && \
    git clone https://github.com/NVlabs/GR00T-WholeBodyControl.git /tmp/groot-wbc && \
    cd /tmp/groot-wbc && git lfs pull

ENV HAS_ROS2=1
RUN echo "🔨 Building SONIC deploy binary (HAS_ROS2=1)..." && \
    cd /tmp/groot-wbc/gear_sonic_deploy && \
    mkdir -p build && \
    cd build && \
    . /opt/ros/humble/setup.sh && \
    cmake -S .. -B . -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON && \
    cmake --build . -j$(nproc) && \
    echo "✅ SONIC build complete"

RUN echo "📁 Extracting SONIC build artifacts..." && \
    mkdir -p /opt/sonic/policy/release /opt/sonic/planner/target_vel/V2 /opt/sonic/reference /opt/sonic/lib && \
    cp /tmp/groot-wbc/gear_sonic_deploy/target/release/g1_deploy_onnx_ref /opt/sonic/ && \
    cp -r /tmp/groot-wbc/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/config /opt/sonic/ && \
    cp -r /tmp/groot-wbc/gear_sonic_deploy/policy/release/* /opt/sonic/policy/release/ && \
    cp -r /tmp/groot-wbc/gear_sonic_deploy/reference/example /opt/sonic/reference/ && \
    cp /tmp/groot-wbc/gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib/$(uname -m)/libddsc*.so* /opt/sonic/lib/ && \
    cp /tmp/groot-wbc/gear_sonic_deploy/thirdparty/unitree_sdk2/thirdparty/lib/$(uname -m)/libddscxx*.so* /opt/sonic/lib/ && \
    echo "✅ SONIC artifacts installed to /opt/sonic/"

ENV LD_LIBRARY_PATH=/opt/sonic/lib:$LD_LIBRARY_PATH

# Download ONNX policy + planner models from HuggingFace
# huggingface_hub is already installed by install_system_deps.sh
RUN echo "📥 Downloading SONIC ONNX models from HuggingFace..." && \
    python3 /tmp/groot-wbc/download_from_hf.py --output-dir /opt/sonic && \
    echo "✅ SONIC models downloaded"

# Clean up the full source tree to save image space
RUN echo "🗑️  Cleaning up SONIC source tree..." && \
    rm -rf /tmp/groot-wbc && \
    echo "✅ Cleanup complete"

# Agent ROS 2 dependencies and Python packages are installed by the
# install_system_deps.sh and install_ros2_humble.sh scripts above.

# --- CycloneDDS + unitree_sdk2py (for AudioClient TTS + SONIC DDS runtime) ---
RUN echo "📦 Building CycloneDDS 0.10.x..." && \
    git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x /cyclonedds && \
    cd /cyclonedds && \
    mkdir build install && \
    cd build && \
    cmake .. -DCMAKE_INSTALL_PREFIX=/cyclonedds/install && \
    cmake --build . --target install && \
    echo "✅ CycloneDDS built"

RUN echo "📦 Installing unitree_sdk2_python..." && \
    git clone https://github.com/unitreerobotics/unitree_sdk2_python.git /unitree_sdk2_python && \
    cd /unitree_sdk2_python && \
    CYCLONEDDS_HOME=/cyclonedds/install pip3 install --no-cache-dir . && \
    echo "✅ unitree_sdk2py installed"

ENV LD_LIBRARY_PATH=/cyclonedds/install/lib:$LD_LIBRARY_PATH

# --- LiDAR SDK ---
# Kept at /Livox-SDK2 (not deleted) because livox_ros_driver2 links against it at build time
RUN echo "📦 Building Livox SDK2..." && \
    git clone https://github.com/Livox-SDK/Livox-SDK2.git /Livox-SDK2 && \
    cd /Livox-SDK2 && \
    mkdir build && \
    cd build && \
    cmake .. && \
    make -j$(nproc) && \
    make install && \
    ldconfig && \
    echo "✅ Livox SDK2 installed"

# --- Agent ROS 2 workspace ---
WORKDIR /ros2_ws
COPY src/ /ros2_ws/src/
COPY scripts/build_packages.sh /ros2_ws/scripts/build_packages.sh
RUN echo "🔨 Building agent ROS 2 workspace..." && \
    bash scripts/build_packages.sh && \
    echo "✅ Agent ROS 2 workspace built"

# Final setup message
ARG CUDA_VERSION
RUN echo "" && \
    echo "🚀 Engram Agent + SONIC Container Ready!" && \
    echo "=====================================" && \
    echo "✅ Architecture: $(uname -m)" && \
    echo "✅ NVIDIA CUDA ${CUDA_VERSION}" && \
    echo "✅ ROS2 Humble Desktop" && \
    echo "✅ ONNX Runtime 1.16.3" && \
    echo "✅ TensorRT (baked in at /opt/TensorRT)" && \
    echo "✅ SONIC deploy binary at /opt/sonic/g1_deploy_onnx_ref" && \
    echo "✅ SONIC models at /opt/sonic/policy/" && \
    echo "✅ Agent ROS 2 workspace at /ros2_ws/" && \
    echo "✅ Jetson auto-detection enabled" && \
    echo "=====================================" && \
    echo ""
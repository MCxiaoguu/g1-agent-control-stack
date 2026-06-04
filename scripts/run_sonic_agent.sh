#!/bin/bash

# Smart ROS2 Development Container with System Detection
# Usage: ./run-ros2-dev.sh [OPTIONS]
#   --rebuild, -r        : Force rebuild of Docker image
#   --help, -h          : Show this help message

# Expects to be run from the repo root
# e.g.: bash scripts/run_sonic_agent.sh

# Parse arguments
FORCE_REBUILD=false
SIM_MODE=false

for arg in "$@"; do
    case $arg in
        --rebuild|-r)
            FORCE_REBUILD=true
            shift
            ;;
        --sim|-s)
            SIM_MODE=true
            shift
            ;;
        --help|-h)
            echo "Engram Agent Docker Launcher"
            echo ""
            echo "Usage: ./run_sonic_agent.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --rebuild, -r        Force rebuild of Docker image"
            echo "  --sim, -s            Simulation mode (UDP-only FastDDS for cross-container DDS)"
            echo "  --help, -h          Show this help message"
            echo ""
            echo "Examples:"
            echo "  ./run_sonic_agent.sh                 # Real robot mode"
            echo "  ./run_sonic_agent.sh --sim           # Connect to Isaac Sim container"
            echo "  ./run_sonic_agent.sh --rebuild       # Force rebuild"
            # TODO: add argument to choose which robot to launch
            exit 0
            ;;
    esac
done

echo "🚀 Engram Agent - SONIC"
echo "================================================="
echo "🏗️  Host Architecture: $(uname -m)"
echo "⚡ Mode: Standard CUDA (for inference/control)"

# Check host NVIDIA driver and CUDA compatibility
if command -v nvidia-smi &> /dev/null; then
    HOST_DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1)
    HOST_CUDA=$(nvidia-smi | grep "CUDA Version:" | sed 's/.*CUDA Version: \([0-9]\+\.[0-9]\+\).*/\1/' | head -n1)
    if [ -n "$HOST_CUDA" ]; then
        echo "🔍 Host NVIDIA Driver: $HOST_DRIVER (CUDA $HOST_CUDA)"
    fi
fi

# Detect system type
SYSTEM_TYPE="generic"
IS_JETSON=false
JETSON_MODEL=""
DOCKERFILE="docker/sonic.Dockerfile"  # Unified Dockerfile for all platforms
IMAGE_NAME="engram-agent-sonic"
CUDA_VERSION="12.4.1"  # Default for x86_64/ARM64

# Enhanced Jetson detection
if [[ "$(uname -m)" == "aarch64" ]]; then
    # Check for Jetson-specific indicators
    if [[ -f "/etc/nv_tegra_release" ]] || \
       [[ -d "/usr/src/jetson_multimedia_api" ]] || \
       ls /etc/apt/sources.list.d/ 2>/dev/null | grep -q jetson || \
       [[ -f "/proc/device-tree/model" && $(cat /proc/device-tree/model 2>/dev/null) =~ "Jetson" ]]; then
        IS_JETSON=true
        SYSTEM_TYPE="jetson"
        # Use closest available CUDA version to Jetson's CUDA
        # Note: Jetson has CUDA 12.6, but Docker images only go up to 12.4.1
        # This is OK - newer driver (12.6) can run older CUDA (12.4.1)
        CUDA_VERSION="12.4.1"  # Closest available to Jetson's 12.6
        
        # Detect Jetson model
        if [[ -f "/proc/device-tree/model" ]]; then
            JETSON_MODEL=$(cat /proc/device-tree/model 2>/dev/null | tr -d '\0' | sed 's/NVIDIA //')
            echo "🤖 Detected Jetson: $JETSON_MODEL"
        else
            echo "🤖 Detected Jetson System"
        fi
        
        # Check JetPack version if available
        if command -v jetson_release &> /dev/null; then
            JETPACK_VERSION=$(jetson_release -v 2>/dev/null | grep "JETPACK" | cut -d' ' -f2 || echo "unknown")
            echo "📦 JetPack Version: $JETPACK_VERSION"
            # should be 6.0
        fi
    fi
fi

# System-specific configuration
case "$SYSTEM_TYPE" in
    jetson)
        echo "✅ Jetson system detected - using CUDA ${CUDA_VERSION}"
        if [ -n "$HOST_CUDA" ]; then
            echo "ℹ️  Host CUDA: $HOST_CUDA, Container CUDA: ${CUDA_VERSION}"
        fi
        echo "✅ Unified Dockerfile with Jetson auto-detection"
        echo "✅ Deep Learning Accelerator (DLA) support enabled"
        echo "✅ TensorRT baked into image"
        ;;
    *)
        echo "✅ Unified multi-architecture support"
        echo "✅ Container CUDA version: ${CUDA_VERSION}"
        
        # Check CUDA version compatibility
        if [ -n "$HOST_CUDA" ]; then
            CUDA_MAJOR_HOST=$(echo "$HOST_CUDA" | cut -d. -f1)
            CUDA_MAJOR_CONTAINER=$(echo "$CUDA_VERSION" | cut -d. -f1)
            
            if [ "$CUDA_MAJOR_CONTAINER" -gt "$CUDA_MAJOR_HOST" ]; then
                echo ""
                echo "⚠️  WARNING: Container CUDA ($CUDA_VERSION) > Host CUDA ($HOST_CUDA)"
                echo "   This may not work! Your driver might be too old."
                echo "   Recommended: Update NVIDIA driver to support CUDA $CUDA_VERSION"
                echo ""
            elif [ "$CUDA_VERSION" != "$HOST_CUDA" ]; then
                echo "ℹ️  Note: Container CUDA ($CUDA_VERSION) differs from host ($HOST_CUDA)"
                echo "   This is OK if your driver supports CUDA $CUDA_VERSION"
            fi
        fi
        
        case $(uname -m) in
            x86_64)
                echo "✅ Full x86_64 support with CUDA and TensorRT"
                ;;
            aarch64)
                echo "✅ ARM64 support (non-Jetson)"
                echo "✅ CUDA support from official NVIDIA images"
                ;;
            *)
                echo "⚠️  Architecture $(uname -m) - experimental support"
                ;;
        esac
        ;;
esac
echo ""

CUDA_BASE_IMAGE="nvidia/cuda"

# Clean up any existing containers (including old names)
docker rm -f engram-agent-sonic 2>/dev/null || true

# Smart Docker image build - only rebuild if needed
BUILD_IMAGE=false
if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
    echo "📦 Image $IMAGE_NAME not found - building..."
    BUILD_IMAGE=true
elif [ "$FORCE_REBUILD" = true ]; then
    echo "📦 Forced rebuild requested..."
    BUILD_IMAGE=true
else
    echo "✅ Using existing Docker image: $IMAGE_NAME"
    echo "   (Use --rebuild or -r to force rebuild)"
fi

if [ "$BUILD_IMAGE" = true ]; then
    echo "📦 Building Docker image: $IMAGE_NAME"
    echo "   Dockerfile: $DOCKERFILE (unified for all platforms)"
    echo "   CUDA Version: $CUDA_VERSION"
    echo "   Base Image: $CUDA_BASE_IMAGE"
    echo "   System Type: $SYSTEM_TYPE"
    
    # Build with repo root as context (run from repo root)
    # Use host networking during build to avoid Jetson iptables-bridge issues and DNS failures
    docker build --network host -f "$DOCKERFILE" -t "$IMAGE_NAME" . \
        --build-arg CUDA_VERSION=$CUDA_VERSION \
        --build-arg CUDA_BASE_IMAGE=$CUDA_BASE_IMAGE \
        --build-arg SYSTEM_TYPE=$SYSTEM_TYPE
fi

# TensorRT is baked into the image - no host mount needed
echo "✅ TensorRT baked into container image at /opt/TensorRT"

ADDITIONAL_MOUNTS=""
DEVICE_MOUNTS=""

if [[ "$SYSTEM_TYPE" == "jetson" ]]; then
    # Jetson: Mount host DLA libraries and CUDA toolkit (kernel-level, can't bake in)
    # Mount NVIDIA DLA libraries from host
    ADDITIONAL_MOUNTS="-v /usr/lib/aarch64-linux-gnu/nvidia:/usr/lib/aarch64-linux-gnu/nvidia:ro"

    # Mount host CUDA toolkit (Jetson commonly needs libcudla with cudla* symbols)
    # Avoid hardcoding CUDA versions (JetPack 5/6 differ); pick newest cuda-* that has targets/aarch64-linux/lib.
    HOST_CUDA_TOOLKIT=""
    if [ -d "/usr/local/cuda/targets/aarch64-linux/lib" ]; then
        HOST_CUDA_TOOLKIT="/usr/local/cuda"
    else
        # Sort so cuda-12.6 > cuda-12.4 > cuda-11.4, etc.
        for cuda_dir in $(ls -d /usr/local/cuda-[0-9]* 2>/dev/null | sort -V -r); do
            if [ -d "$cuda_dir/targets/aarch64-linux/lib" ]; then
                HOST_CUDA_TOOLKIT="$cuda_dir"
                break
            fi
        done
    fi

    if [ -n "$HOST_CUDA_TOOLKIT" ]; then
        echo "✅ Host CUDA toolkit found: $HOST_CUDA_TOOLKIT (mounting to container)"
        ADDITIONAL_MOUNTS="$ADDITIONAL_MOUNTS -v $HOST_CUDA_TOOLKIT:$HOST_CUDA_TOOLKIT:ro"
    else
        echo "⚠️  Host CUDA toolkit not found under /usr/local/cuda-*/targets/aarch64-linux/lib"
        echo "    If DLA (cudla) linking fails, install JetPack dev components on host"
    fi

    # Mount Jetson info if available
    if [ -f "/etc/nv_tegra_release" ]; then
        ADDITIONAL_MOUNTS="$ADDITIONAL_MOUNTS -v /etc/nv_tegra_release:/etc/nv_tegra_release:ro"
    fi

    # Add Jetson device mounts for GPU access (only if they exist)
    DEVICE_MOUNTS=""
    JETSON_DEVICES=(
        "/dev/nvidia0"
        "/dev/nvidiactl"
        "/dev/nvidia-modeset"
        "/dev/nvhost-ctrl"
        "/dev/nvhost-ctrl-gpu"
        "/dev/nvhost-prof-gpu"
        "/dev/nvmap"
        "/dev/nvhost-gpu"
        "/dev/nvhost-as-gpu"
        "/dev/nvhost-vic"
        "/dev/tegra-crypto"
    )

    for device in "${JETSON_DEVICES[@]}"; do
        if [ -e "$device" ]; then
            DEVICE_MOUNTS="$DEVICE_MOUNTS --device $device:$device"
        fi
    done

    if [ -z "$DEVICE_MOUNTS" ]; then
        echo "⚠️  Warning: No Jetson GPU devices found in /dev/"
    fi

    # Mount cuDNN if available
    if ls /usr/lib/aarch64-linux-gnu/libcudnn* >/dev/null 2>&1; then
        echo "✅ cuDNN libraries found on host"
    fi

    # Check for DLA libraries
    if [ -f "/usr/lib/aarch64-linux-gnu/nvidia/libnvcudla.so" ]; then
        echo "✅ Deep Learning Accelerator (DLA) libraries available"
    else
        echo "⚠️  DLA libraries not found - will run without DLA acceleration"
    fi
fi

# FastRTPS profile is baked into the image at /opt/sonic/config/fastrtps_profile.xml
echo "✅ FastRTPS production profile baked into image"

echo ""
echo "🐳 Launching $SYSTEM_TYPE-optimized container..."

# Determine GPU runtime settings
GPU_SETTINGS=""
if docker info 2>/dev/null | grep -q "Runtimes.*nvidia"; then
    # nvidia runtime is available
    if [[ "$SYSTEM_TYPE" == "jetson" ]]; then
        GPU_SETTINGS="--runtime nvidia --gpus all"
    else
        GPU_SETTINGS="--gpus all"
    fi
else
    # nvidia runtime not available, use --gpus all (works with Docker 19.03+)
    if command -v nvidia-smi &> /dev/null; then
        echo "ℹ️  Using --gpus all (nvidia runtime not configured)"
        GPU_SETTINGS="--gpus all"
    else
        echo "⚠️  Warning: No NVIDIA GPU support detected"
        GPU_SETTINGS=""
    fi
fi

# Simulation mode: mount UDP-only FastDDS profile to avoid SHM failures between containers
SIM_MOUNTS=""
SIM_ENV=""
if [ "$SIM_MODE" = true ]; then
    echo "🎮 Simulation mode: enabling UDP-only FastDDS profile"
    SIM_MOUNTS="-v $(pwd)/configs/fastdds_udp.xml:/etc/fastdds_udp.xml:ro"
    SIM_ENV="-e FASTRTPS_DEFAULT_PROFILES_FILE=/etc/fastdds_udp.xml"
fi

# Run the container with system-specific configuration
docker run -it --rm \
    --name "$IMAGE_NAME" \
    --network host \
    --privileged \
    $GPU_SETTINGS \
    -v "$(pwd):/ros2_ws:rw" \
    -v /dev:/dev \
    $SIM_MOUNTS \
    $ADDITIONAL_MOUNTS \
    $DEVICE_MOUNTS \
    $SIM_ENV \
    -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    -e ROS_DOMAIN_ID=0 \
    -e NVIDIA_VISIBLE_DEVICES=all \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    -e SYSTEM_TYPE="$SYSTEM_TYPE" \
    -e IS_JETSON="$IS_JETSON" \
    -e JETSON_MODEL="$JETSON_MODEL" \
    -w /ros2_ws \
    "$IMAGE_NAME" \
    bash -c "
        echo ''
        if [[ \"\$SYSTEM_TYPE\" == \"jetson\" ]]; then
            echo '🤖 Engram Agent + SONIC (Jetson)'
            echo '============================================'
            echo '📦 Jetson CUDA + DLA Integration'

            # Match bare-metal builds: if a host CUDA toolkit is mounted, prefer it.
            # Choose /usr/local/cuda if it has targets/aarch64-linux; otherwise pick newest cuda-*.
            if [ -d '/usr/local/cuda/targets/aarch64-linux/lib' ]; then
                export CUDAToolkit_ROOT='/usr/local/cuda'
                export CUDA_HOME='/usr/local/cuda'
            else
                BEST_CUDA=\$(ls -d /usr/local/cuda-[0-9]* 2>/dev/null | sort -V -r | head -n1)
                if [ -n \"\$BEST_CUDA\" ] && [ -d \"\$BEST_CUDA/targets/aarch64-linux/lib\" ]; then
                    export CUDAToolkit_ROOT=\"\$BEST_CUDA\"
                    export CUDA_HOME=\"\$BEST_CUDA\"
                fi
            fi

            # Ensure NVIDIA library path is in linker configuration for DLA
            if [ -d '/usr/lib/aarch64-linux-gnu/nvidia' ]; then
                echo '/usr/lib/aarch64-linux-gnu/nvidia' > /etc/ld.so.conf.d/nvidia.conf
                ldconfig
                echo '✅ NVIDIA DLA libraries configured'
            fi
        else
            echo '🎯 Engram Agent + SONIC'
            echo '========================================='
            echo '📦 NVIDIA CUDA Multi-Architecture'
        fi
        echo ''

        # Fix Git ownership issue for mounted directory
        git config --global --add safe.directory /ros2_ws

        # Source ROS 2 environment
        source /opt/ros/humble/setup.bash
        source /ros2_ws/install/setup.bash 2>/dev/null || true
        export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
        export LD_LIBRARY_PATH='/opt/sonic/lib:/cyclonedds/install/lib:/opt/TensorRT/lib:/opt/onnxruntime/lib:/usr/local/cuda/lib64:\$LD_LIBRARY_PATH'
        export FASTRTPS_DEFAULT_PROFILES_FILE='/opt/sonic/config/fastrtps_profile.xml'

        # Status check
        echo '📊 Environment Status:'
        if [[ \"\$SYSTEM_TYPE\" == \"jetson\" ]]; then
            echo \"  🤖 System: Jetson \$JETSON_MODEL\"
        fi
        echo \"  🏗️  Architecture: \$(uname -m)\"
        echo \"  ✅ ROS2 Humble\"
        echo '  ✅ ONNX Runtime 1.16.3'
        echo '  ✅ TensorRT (baked in at /opt/TensorRT)'
        [ -f '/opt/sonic/g1_deploy_onnx_ref' ] && echo '  ✅ SONIC deploy binary' || echo '  ❌ SONIC binary not found'
        [ -d '/opt/sonic/policy/release' ] && echo '  ✅ SONIC policy models' || echo '  ❌ SONIC models not found'
        command -v nvcc >/dev/null 2>&1 && echo \"  ✅ CUDA \$(nvcc --version | grep release | cut -d' ' -f5 | cut -d',' -f1 2>/dev/null || echo 'Toolkit')\" || echo '  ⚠️  CUDA Toolkit not in PATH'

        # Jetson-specific checks
        if [[ \"\$SYSTEM_TYPE\" == \"jetson\" ]]; then
            [ -f '/usr/lib/aarch64-linux-gnu/nvidia/libnvcudla.so' ] && echo '  ✅ Deep Learning Accelerator (DLA) ready' || echo '  ⚠️  DLA libraries not found'
            nvidia-smi 2>/dev/null | grep -q 'GPU' && echo '  ✅ GPU acceleration available' || echo '  ⚠️  GPU not detected (check device mounts)'
        fi

        echo ''
        echo '🛠️  Quick Commands:'
        echo '   /opt/sonic/g1_deploy_onnx_ref  # Run SONIC deploy'
        echo '   ros2 launch g1_agent_bringup ...  # Launch agent stack'
        echo ''
        echo 'Ready! 🚀'
        echo ''

        exec bash
    "
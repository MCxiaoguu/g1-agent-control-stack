sudo apt install software-properties-common
sudo add-apt-repository universe
sudo apt update && sudo apt install curl -y
export ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F "tag_name" | awk -F'"' '{print $4}')
curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo ${UBUNTU_CODENAME:-${VERSION_CODENAME}})_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb
sudo apt update
sudo apt upgrade
sudo apt install ros-humble-ros-base \ 
                ros-humble-dev-tools \
                ros-humble-robot-state-publisher \
                ros-humble-xacro \
                ros-humble-foxglove-bridge \
                ros-humble-rmw-fastrtps-cpp \
                ros-humble-rmw-cyclonedds-cpp \
                ros-humble-tf-transformations \
                python3-colcon-common-extensions \
                git-lfs
git lfs install --skip-repo
sudo apt install -y \
  ros-humble-realsense2-camera \
  ros-humble-realsense2-description \
  ros-humble-robot-state-publisher \
  ros-humble-xacro \
  ros-humble-tf2-ros \
  ros-humble-robot-localization \
  ros-humble-rtabmap-ros \
  ros-humble-octomap \
  ros-humble-octomap-msgs \
  ros-humble-octomap-server \
  ros-humble-octomap-rviz-plugins \
  ros-humble-navigation2 \
  ros-humble-nav2-bringup \
  ros-humble-pointcloud-to-laserscan \
  ros-humble-foxglove-bridge \
  ros-humble-rmw-cyclonedds-cpp
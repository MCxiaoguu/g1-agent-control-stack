cmake_minimum_required(VERSION 3.8)
project(g1_agent_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/MotionModeInfo.msg"
  "msg/MotionModeList.msg"
  "msg/MotionModeStatus.msg"
  "srv/Describe.srv"
  "srv/ExecuteMotion.srv"
  "srv/GetObjects.srv"
  "srv/ProjectPixel.srv"
  "srv/ActivateMode.srv"
  DEPENDENCIES geometry_msgs std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()

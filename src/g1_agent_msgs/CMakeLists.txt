cmake_minimum_required(VERSION 3.8)
project(g1_agent_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/Describe.srv"
  "srv/ExecuteMotion.srv"
  "srv/GetObjects.srv"
  "srv/PixelToPose.srv"
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()

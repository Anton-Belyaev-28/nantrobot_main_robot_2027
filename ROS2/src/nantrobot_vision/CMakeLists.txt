cmake_minimum_required(VERSION 3.8)
project(nantrobot_vision)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(DIRECTORY launch config
    DESTINATION share/${PROJECT_NAME})

install(PROGRAMS scripts/vision_node.py scripts/calibrate_camera.py scripts/calibrate_mount.py
    DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_vision test/test_vision.py TIMEOUT 180)
  ament_add_pytest_test(test_calibration test/test_calibration.py)
  ament_add_pytest_test(test_node test/test_node.py TIMEOUT 120)
endif()

ament_package()

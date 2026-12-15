cmake_minimum_required(VERSION 3.0.2)
project(a4_detector)
find_package(catkin REQUIRED COMPONENTS cv_bridge rospy sensor_msgs)
catkin_package()
catkin_install_python(PROGRAMS scripts/a4_detector_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

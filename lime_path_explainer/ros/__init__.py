"""Optional ROS2 (rclpy) layer.

Importing this subpackage never fails just because ROS or the ML stack is
missing -- it sets capability flags instead, so ``colcon build`` and the headless
apps are unaffected. See :mod:`lime_path_explainer.ros._ros_guard`.
"""

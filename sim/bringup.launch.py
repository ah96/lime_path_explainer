"""Optional full-fidelity bringup: Gazebo + Nav2 (TEB) + the explainer node.

NOT required for the headless reproduction. Requires Nav2, Gazebo and the TEB
controller plugin to be installed (see README_FULLSIM.md). When run, the
explainer node is started with ``planner_backend:=ros2_controller`` so LIME
queries the *real* TEB controller instead of the built-in elastic-band planner.

This file is intentionally a documented scaffold: the exact Gazebo/Nav2 include
paths depend on your installed versions, so adapt the commented blocks below.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("lime_path_explainer")
    nav2_params = os.path.join(pkg, "sim", "nav2_params.yaml")

    # --- The blocks below require Nav2 + Gazebo to be installed. Uncomment and
    #     adapt to your environment (see README_FULLSIM.md). ---
    #
    # gazebo = IncludeLaunchDescription(... gazebo_ros / launch / gazebo.launch.py,
    #     world=os.path.join(pkg, "sim", "worlds", "doorway.world"))
    # nav2 = IncludeLaunchDescription(... nav2_bringup / launch / navigation_launch.py,
    #     params_file=nav2_params)

    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=nav2_params),
        # gazebo,
        # nav2,
        Node(
            package="lime_path_explainer",
            executable="lime_path_node",
            name="lime_path_explainer",
            output="screen",
            parameters=[{"planner_backend": "ros2_controller"}],
        ),
    ])

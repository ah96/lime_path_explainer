"""Launch the (optional) live LIME path-explainer node + RViz.

This brings up only the explainer node and RViz; it assumes a navigation stack
(costmap + global plan + odometry) is already publishing. For a full
self-contained Gazebo + Nav2 bringup see ``sim/bringup.launch.py``.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("lime_path_explainer")
    rviz_config = os.path.join(pkg, "rviz", "lime_path.rviz")

    use_rviz = LaunchConfiguration("rviz")
    mode = LaunchConfiguration("mode")

    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("mode", default_value="one_off",
                              description="one_off or full_2n"),
        Node(
            package="lime_path_explainer",
            executable="lime_path_node",
            name="lime_path_explainer",
            output="screen",
            parameters=[{"mode": mode}],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            arguments=["-d", rviz_config],
            condition=IfCondition(use_rviz),
            output="screen",
        ),
    ])

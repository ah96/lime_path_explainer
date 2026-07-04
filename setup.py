import os
from glob import glob

from setuptools import find_packages, setup

package_name = "lime_path_explainer"


def data_tree(dest_root, src_root):
    """Mirror ``src_root`` under ``share/<pkg>/dest_root`` for ament installs."""
    entries = []
    for path in glob(os.path.join(src_root, "**", "*"), recursive=True):
        if os.path.isfile(path):
            dest = os.path.join("share", package_name, dest_root, os.path.dirname(os.path.relpath(path, src_root)))
            entries.append((dest, [path]))
    return entries


data_files = [
    ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
    ("share/" + package_name, ["package.xml"]),
    (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    (os.path.join("share", package_name, "rviz"), glob("rviz/*.rviz")),
    (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
]
# Ship the baked scenarios + sim scaffold so the installed package is usable.
data_files += data_tree("data", "data")
data_files += data_tree("sim", "sim")

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=data_files,
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Amar Halilovic",
    maintainer_email="amar.halilovic@uni-ulm.de",
    description="Explaining local path plans using LIME (RAAD 2022 reconstruction).",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            # Headless reproduction (run in the Python venv, no ROS needed).
            "lpe_explain_scenario = lime_path_explainer.apps.explain_scenario:main",
            "lpe_reproduce_figures = lime_path_explainer.apps.reproduce_figures:main",
            "lpe_build_scenarios = lime_path_explainer.scenarios.build_paper_scenarios:main",
            # Optional ROS2 node (needs rclpy + the ML deps importable together).
            "lime_path_node = lime_path_explainer.ros.lime_path_node:main",
        ],
    },
)

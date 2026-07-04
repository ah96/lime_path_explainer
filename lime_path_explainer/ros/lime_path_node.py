"""Optional rclpy node wrapping the headless LIME path explainer.

Subscribes to the local costmap, the global plan and odometry; on each costmap
update (throttled) it runs :class:`LimePathExplainer` and publishes the coloured
explanation image, a coloured 3D explanation layer, and the raw coefficients.

This module imports cleanly even without ROS/ML: the node class is only defined
when both are available, and ``main`` reports a clear message otherwise.
"""

from __future__ import annotations

from ._ros_guard import HAVE_ROS, unavailable_reason

if HAVE_ROS:  # pragma: no cover - requires a full ROS2 + ML environment
    import struct

    import numpy as np
    import rclpy
    from geometry_msgs.msg import Point
    from nav_msgs.msg import OccupancyGrid, Odometry, Path
    from rclpy.node import Node
    from sensor_msgs.msg import Image, PointCloud2, PointField
    from std_msgs.msg import Float32MultiArray

    from ..core import CostmapInfo, LimePathExplainer, Pose2D, ScenarioInstance
    from ..core.geometry import yaw_from_quaternion
    from ..core.planner import ElasticBandPlanner

    def occupancy_to_costmap(msg: "OccupancyGrid"):
        info = CostmapInfo(
            resolution=msg.info.resolution,
            origin_x=msg.info.origin.position.x,
            origin_y=msg.info.origin.position.y,
            width=msg.info.width,
            height=msg.info.height,
        )
        grid = np.array(msg.data, dtype=np.int16).reshape(msg.info.height, msg.info.width)
        return grid, info

    def path_to_array(msg: "Path"):
        return np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses])

    class LimePathExplainerNode(Node):
        def __init__(self):
            super().__init__("lime_path_explainer")
            self.declare_parameter("costmap_topic", "/local_costmap/costmap")
            self.declare_parameter("global_plan_topic", "/plan")
            self.declare_parameter("odom_topic", "/odom")
            self.declare_parameter("mode", "one_off")
            self.declare_parameter("min_period_s", 1.0)

            self._costmap = None
            self._global_plan = None
            self._pose = Pose2D(0.0, 0.0, 0.0)
            self._last_stamp = 0.0

            self.explainer = LimePathExplainer(
                ElasticBandPlanner(),
                mode=self.get_parameter("mode").value,
            )

            self.create_subscription(
                OccupancyGrid, self.get_parameter("costmap_topic").value,
                self._on_costmap, 1)
            self.create_subscription(
                Path, self.get_parameter("global_plan_topic").value,
                self._on_plan, 1)
            self.create_subscription(
                Odometry, self.get_parameter("odom_topic").value, self._on_odom, 1)

            self.pub_image = self.create_publisher(Image, "/lime_path/explanation_image", 1)
            self.pub_layer = self.create_publisher(PointCloud2, "/lime_path/explanation_layer", 1)
            self.pub_coef = self.create_publisher(Float32MultiArray, "/lime_path/coefficients", 1)
            self.get_logger().info("lime_path_explainer node ready; waiting for costmap + plan.")

        def _on_plan(self, msg):
            self._global_plan = path_to_array(msg)

        def _on_odom(self, msg):
            p = msg.pose.pose
            self._pose = Pose2D(
                p.position.x, p.position.y,
                yaw_from_quaternion(p.orientation.z, p.orientation.w))

        def _on_costmap(self, msg):
            now = self.get_clock().now().nanoseconds * 1e-9
            if now - self._last_stamp < float(self.get_parameter("min_period_s").value):
                return
            if self._global_plan is None:
                self.get_logger().warn("waiting for global plan...", throttle_duration_sec=5.0)
                return
            self._last_stamp = now
            grid, info = occupancy_to_costmap(msg)
            instance = ScenarioInstance(
                costmap=grid, costmap_info=info, global_plan=self._global_plan,
                start_pose=self._pose, name="live")
            result = self.explainer.explain(instance)
            self._publish(result, info, msg.header)

        def _publish(self, result, info, header):
            img = (result.explanation_image * 255).astype(np.uint8)
            msg = Image()
            msg.header = header
            msg.height, msg.width = img.shape[:2]
            msg.encoding = "rgb8"
            msg.step = 3 * msg.width
            msg.data = img.tobytes()
            self.pub_image.publish(msg)

            self.pub_layer.publish(self._make_cloud(result, info, header))

            coef = Float32MultiArray()
            for label in result.explanation.order:
                coef.data.append(float(label))
                coef.data.append(float(result.coefficients[label]))
            coef.data.append(float(result.original_deviation))
            self.pub_coef.publish(coef)

        def _make_cloud(self, result, info, header):
            img = result.explanation_image
            pts = []
            h, w = img.shape[:2]
            for row in range(h):
                for col in range(w):
                    r, g, b = (img[row, col] * 255).astype(int)
                    if r == 0 and g == 0 and b == 0:
                        continue
                    x = info.origin_x + (col + 0.5) * info.resolution
                    y = info.origin_y + (row + 0.5) * info.resolution
                    rgb = struct.unpack("f", struct.pack("I", (int(r) << 16) | (int(g) << 8) | int(b)))[0]
                    pts.append((x, y, 0.0, rgb))
            cloud = PointCloud2()
            cloud.header = header
            cloud.height = 1
            cloud.width = len(pts)
            cloud.fields = [
                PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
                PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
                PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
                PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
            ]
            cloud.is_bigendian = False
            cloud.point_step = 16
            cloud.row_step = cloud.point_step * len(pts)
            cloud.is_dense = True
            cloud.data = b"".join(struct.pack("ffff", *p) for p in pts)
            return cloud


def main(args=None):
    if not HAVE_ROS:
        print("lime_path_explainer node unavailable:", unavailable_reason())
        print("The headless apps (lpe_explain_scenario, lpe_reproduce_figures) "
              "do not need ROS and are the supported path.")
        return 0
    rclpy.init(args=args)
    node = LimePathExplainerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

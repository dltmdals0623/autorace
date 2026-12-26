import rclpy, cv2, numpy as np
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage

rclpy.init()
n = rclpy.create_node('viewer')

def cb(m):
    cv2.imshow('raw', cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR))
    cv2.waitKey(1)

n.create_subscription(CompressedImage, '/csi_camera_1/compressed', cb,
                      QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
rclpy.spin(n)
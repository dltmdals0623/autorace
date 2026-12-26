import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from std_msgs.msg import String
from sensor_msgs.msg import Image, CompressedImage
from cv_bridge import CvBridge, CvBridgeError
from ament_index_python.packages import get_package_share_directory

import cv2
import numpy as np
import subprocess
import shlex
import pickle
import os

class CsiCameraPublisher(Node):
    def __init__(self):
        super().__init__('csi_cam_publsiher')
        self.qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT, 
            history=HistoryPolicy.KEEP_LAST, 
            depth=1,
            durability=DurabilityPolicy.VOLATILE
        )
        
        self.csi_cam_publisher = self.create_publisher(Image, '/csi_camera1/image_raw', self.qos_profile)
        self.csi_cam_compressed_publisher = self.create_publisher(CompressedImage, '/csi_camera_1/compressed', self.qos_profile)
        self.cmd = 'rpicam-vid --inline --nopreview -t 0 --codec mjpeg --width 640 --height 480 --framerate 30 --hflip --vflip --quality 70 --flush -o - --camera 0'
        self.process = subprocess.Popen(shlex.split(self.cmd), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.bridge = CvBridge()
        self.buffer = b""
        print(os.getcwd())  
        self.publish_compressed_img()

    def publish_compressed_img(self):
        while True:
            self.buffer += self.process.stdout.read1(65536)
            b = self.buffer.rfind(b'\xff\xd9')
            if b == -1:
                continue
            a = self.buffer.rfind(b'\xff\xd8', 0, b)
            jpg = self.buffer[a:b+2] if a != -1 else None
            self.buffer = self.buffer[b+2:]
            if jpg is None:
                continue

            msg = CompressedImage()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.format = 'jpeg'
            msg.data = jpg
            self.csi_cam_compressed_publisher.publish(msg)



def main(args=None):
    rclpy.init(args=args)
    node = CsiCameraPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard Interrupt (SIGINT)')
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()


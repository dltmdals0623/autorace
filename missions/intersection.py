import rclpy                                                        #type: ignore
from rclpy.qos import QoSProfile                                    #type: ignore
from rclpy.qos import ReliabilityPolicy                             #type: ignore
from rclpy.lifecycle import LifecycleNode                           #type: ignore
from rclpy.lifecycle import State, TransitionCallbackReturn         #type: ignore
from std_msgs.msg import String                                     #type: ignore
from sensor_msgs.msg import CompressedImage                         #type: ignore
from cv_bridge import CvBridge                                      #type: ignore
from . import tracker as tr
import numpy as np
import cv2
import os


SIGN_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'traffic_sign')


def load_template(name):
    img = cv2.imread(os.path.join(SIGN_DIR, name), 0)
    if img is None:
        img = cv2.imread(os.path.join(SIGN_DIR, 'empty_img.jpg'), 0)
    if img is None:
        img = np.zeros((50, 50), np.uint8)
    return img


class Intersection(LifecycleNode):  #라이프사이클 노드 정의
    def __init__(self):             #노드 초기화
        super().__init__('interSection')
        self.get_logger().info('Lifecycle node created.')
        self.activate = False
        self.canvas = None
        self.mission_state = 'none'
        self.L_template = load_template('intersection_left.jpg')
        self.R_template = load_template('intersection_right.jpg')
        # self.S_template = load_template('intersection_stop.jpg')

    def on_configure(self, state: State):   #노드 세팅단계 전환
        self.get_logger().info('Configuring...')
        self.qos_profile = QoSProfile(depth=1)

        self.CompressedImage = self.create_subscription(CompressedImage, '/csi_camera_1/compressed', self.img_callback, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))    #카메라 이미지 구독
        self.mission_state_publisher = self.create_lifecycle_publisher(String, '/mission_state', self.qos_profile) #미션 상태 발행
        self.create_subscription(String, '/mission_state', self.check_mission, self.qos_profile)
        self.info_publisher = self.create_publisher(String, '/mission_info', self.qos_profile)
        self.direction_publisher = self.create_lifecycle_publisher(String, '/direction', self.qos_profile)   #추적할 라인 방향 발행

        self.traffic_sign = []

        self.traffic_img = None

        cv2.namedWindow('intersection')
        cv2.setMouseCallback('intersection', self.select_roi)
        
        self.cv_bridge = CvBridge()

        self.get_logger().info('Configuring Complete')
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State):    #노드 활성화단계 전환
        self.get_logger().info('Activating...')
        self.activate = True
        self.direction_publisher.on_activate(state)
        self.mission_state_publisher.on_activate(state)
        
        self.get_logger().info('Activating Complete')
        return super().on_activate(state)

    def on_deactivate(self, state: State):  #노드 비활성화단계 전환
        self.get_logger().info('Deactivating...')
        self.activate = False
        self.direction_publisher.on_deactivate(state)
        self.mission_state_publisher.on_deactivate(state)
        
        self.canvas, self.panel = None, None
        cv2.destroyAllWindows()
        cv2.waitKey(1)

        self.get_logger().info('Deactivating Complete')
        return super().on_deactivate(state)

    def on_cleanup(self, state: State):     #노드 초기화단계 전환
        self.get_logger().info('CleanUp...')
        self.destroy_subscription(self.CompressedImage)
        self.destroy_publisher(self.direction_publisher)
        self.destroy_publisher(self.mission_state_publisher)
        
        self.get_logger().info('CleanUp Complete')
        return super().on_cleanup(state)

    def on_shutdown(self, state: State):    #노드 종료단계 전환
        self.get_logger().info('Shutdowning...')
        self.activate = False
        self.destroy_publisher(self.mission_state_publisher)
        cv2.destroyAllWindows()
        cv2.waitKey(1)

        self.get_logger().info('Shutdowning Complete')
        return super().on_shutdown(state)

    def img_callback(self, img):
        if self.activate == True:
            self.info_publisher.publish(String(data="intersection:scanning"))

            src = self.cv_bridge.compressed_imgmsg_to_cv2(img, "bgr8")
            cam_h, cam_w = src.shape[:2]

            gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
            gray[:, :int(cam_w//4)] = 0

            cv2.imshow("left_sign", self.L_template)
            w, h = self.L_template.shape[::-1]
            box_loc = self.match_template(gray, self.L_template)
            
            # 검출된 박스 시각화 후 방향 판단
            for box in zip(*box_loc[::-1]):
                sx, sy = box
                ex, ey = sx+ w, sy + h
                cv2.rectangle(src, (sx, sy), (ex, ey), (0, 255, 0), 1)
                msg = String()
                msg.data = 'left'
                self.direction_publisher.publish(msg)
                self.get_logger().info("left check!")
                self.info_publisher.publish(String(data="intersection:left"))
                msg.data = 'interSection'
                self.mission_state_publisher.publish(msg)
                cv2.destroyAllWindows()
                self.activate = False
                return
            
            cv2.imshow("right_sign", self.R_template)
            w, h = self.R_template.shape[::-1]
            box_loc = self.match_template(gray, self.R_template)
            
            for box in zip(*box_loc[::-1]):
                sx, sy = box
                ex, ey = sx+ w, sy + h
                cv2.rectangle(src, (sx, sy), (ex, ey), (0, 0, 255), 1)
                msg = String()
                msg.data = 'right'
                self.direction_publisher.publish(msg)
                self.get_logger().info("right check!")
                self.info_publisher.publish(String(data="intersection:right"))
                msg.data = 'interSection'
                self.mission_state_publisher.publish(msg)
                cv2.destroyAllWindows()
                self.activate = False
                return

            # cv2.imshow("stop_sign", self.S_template)
            # w, h = self.S_template.shape[::-1]
            # box_loc = self.match_template(gray, self.S_template)
            
            # for box in zip(*box_loc[::-1]):
            #     sx, sy = box
            #     ex, ey = sx+ w, sy + h
            #     cv2.rectangle(src, (sx, sy), (ex, ey), (0, 0, 255), 1)
            #     msg = String()
            #     msg.data = 'both'
            #     self.direction_publisher.publish(msg)
            #     self.get_logger().info("intersection end!")
            #     msg.data = 'interSection'
            #     self.mission_state_publisher.publish(msg)
            #     self.activate = False
            #     cv2.destroyAllWindows()
            #     return
        
            try:
                self.traffic_img = src[self.traffic_sign[0][1]:self.traffic_sign[1][1], self.traffic_sign[0][0]:self.traffic_sign[1][0]].copy()

                cv2.rectangle(src, self.traffic_sign[0], self.traffic_sign[1], (0, 255, 0), 2)
                cv2.imshow('traffic_sign', self.traffic_img)
            except Exception as e:
                pass

            cv2.imshow('intersection', src)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                cv2.destroyAllWindows()
                self.activate = False
                self.destroy_node()
                rclpy.shutdown()
            
            elif key == ord('a'):
                filename = os.path.join(SIGN_DIR, "intersection_left.jpg")
                cv2.imwrite(filename, self.traffic_img)
                self.get_logger().info("left 저장")
            
            elif key == ord('d'):
                filename = os.path.join(SIGN_DIR, "intersection_right.jpg")
                cv2.imwrite(filename, self.traffic_img)
                self.get_logger().info("right 저장")

            elif key == ord('s'):
                filename = os.path.join(SIGN_DIR, "intersection_stop.jpg")
                cv2.imwrite(filename, self.traffic_img)
                self.get_logger().info("stop 저장")
    
    def match_template(self, gray, template):
        w, h = template.shape[::-1]
                
        # 매칭 결과 저장
        result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        thresh = 0.8
        box_loc = np.where(result >= thresh)
        
        return box_loc

    def select_roi(self, event, x, y, flags, param):
        # 좌클릭 시 표지판 이미지 시작 좌표 저장
        if event == cv2.EVENT_LBUTTONDOWN:
            self.traffic_sign = [(x, y)]
        
        # 드래그 후에 표지판 이미지 끝 좌표 저장
        elif event == cv2.EVENT_LBUTTONUP:
            self.traffic_sign.append((x, y))

    def check_mission(self, msg):
        self.mission_state = msg.data

def main(args=None):
    rclpy.init(args=args)
    node = Intersection()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard Interrupt (SIGINT)')
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
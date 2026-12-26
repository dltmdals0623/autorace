import rclpy                                                        #type: ignore
from rclpy.qos import QoSProfile                                    #type: ignore
from rclpy.qos import ReliabilityPolicy                             #type: ignore
from rclpy.lifecycle import LifecycleNode                           #type: ignore
from rclpy.lifecycle import State, TransitionCallbackReturn         #type: ignore
from std_msgs.msg import String                                     #type: ignore
from sensor_msgs.msg import CompressedImage                         #type: ignore
from cv_bridge import CvBridge, CvBridgeError                       #type: ignore
from . import tracker as tr
import numpy as np
import cv2
from rclpy.lifecycle import State, TransitionCallbackReturn   #type: ignore


R_MIN = np.array([  0, 158, 225])
R_MAX = np.array([180, 255, 255])

G_MIN = np.array([ 38, 125, 180])
G_MAX = np.array([ 81, 255, 255])



def draw_panel(img, lines, alpha=0.5):
    font = cv2.FONT_HERSHEY_SIMPLEX
    w = max(cv2.getTextSize(t, font, 0.5, 1)[0][0] for t in lines) + 20
    h = len(lines) * 22 + 12
    H, W = img.shape[:2]
    x0, y0 = max(W - w - 10, 0), 10
    roi = img[y0:y0 + h, x0:x0 + w]
    cv2.addWeighted(np.zeros_like(roi), alpha, roi, 1 - alpha, 0, roi)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (x0 + 10, y0 + 22 + i * 22), font, 0.5, (255, 255, 255), 1)


class LineTracing(LifecycleNode):   #라이프사이클 노드 정의
    def __init__(self):             #노드 초기화
        super().__init__('trafficLight')
        self.get_logger().info('Lifecycle node created.')
        self.activate = False 
        self.mission_state = 'none'


    def on_configure(self, state: State):   #노드 세팅단계 전환
        self.get_logger().info('Configuring...')
        self.qos_profile = QoSProfile(depth=1) #통신 버퍼 크기 

        self.CompressedImage = self.create_subscription(CompressedImage, '/csi_camera_1/compressed', self.img_callback, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))    #카메라 이미지 구독
        self.get_logger().info("real node mode")
        self.mission_state_publisher = self.create_lifecycle_publisher(String, '/mission_state', self.qos_profile) #미션 상태 발행
        self.create_subscription(String, '/mission_state', self.check_mission, self.qos_profile)
        self.info_publisher = self.create_publisher(String, '/mission_info', self.qos_profile)
        self.line_motor_publisher = self.create_lifecycle_publisher(String, '/line_motor_state', self.qos_profile)     #라인트레이싱 상태 구독
        self.gui_timer = self.create_timer(0.03, self.gui_callback)

        self.cv_bridge = CvBridge()
        self.frame=None
        self.red, self.green = None, None
        self.standBy=False

        self.get_logger().info('Configuring Complete')
        return TransitionCallbackReturn.SUCCESS         #상태 전환 성공 반환

    def on_activate(self, state: State):    #노드 활성화단계 전환
        self.get_logger().info('Activating...')
        self.activate = True
        self.line_motor_publisher.on_activate(state)
        self.mission_state_publisher.on_activate(state)
        
        self.get_logger().info('Activating Complete')
        return super().on_activate(state)

    def on_deactivate(self, state: State):  #노드 비활성화단계 전환
        self.get_logger().info('Deactivating...')
        self.activate = False
        self.line_motor_publisher.on_deactivate(state)
        self.mission_state_publisher.on_deactivate(state)
        
        cv2.destroyAllWindows()
        cv2.waitKey(1)

        self.get_logger().info('Deactivating Complete')
        return super().on_deactivate(state)

    def on_cleanup(self, state: State):     #노드 초기화단계 전환
        self.get_logger().info('CleanUp...')
        self.destroy_publisher(self.line_motor_publisher)
        self.destroy_publisher(self.mission_state_publisher)

        self.get_logger().info('CleanUp Complete')
        return super().on_cleanup(state)

    def on_shutdown(self, state: State):    #노드 종료단계 전환
        self.get_logger().info('Shutdowning...')
        self.activate = False
        self.destroy_publisher(self.line_motor_publisher)
        self.destroy_publisher(self.mission_state_publisher)
        self.destroy_timer(self.gui_timer)
        
        cv2.destroyAllWindows()
        cv2.waitKey(1)

        self.get_logger().info('Shutdowning Complete')
        return super().on_shutdown(state)
        

    def img_callback(self, img):
        if self.activate == True:
            self.info_publisher.publish(String(data=f"traffic:standBy={self.standBy}"))

            try:
                src = self.cv_bridge.compressed_imgmsg_to_cv2(img, "bgr8")
                dst = cv2.GaussianBlur(src,(0,0),2)
                hsv = cv2.cvtColor(dst,cv2.COLOR_BGR2HSV)

                self.red = cv2.bitwise_or(cv2.inRange(hsv, R_MIN, np.array([R_MIN[0]+10,R_MAX[1],R_MAX[2]])), cv2.inRange(hsv, np.array([R_MAX[0]-10,R_MIN[1],R_MIN[2]]), R_MAX))
                self.green = cv2.inRange(hsv, G_MIN, G_MAX)
                redred = tr.extract_contours(self.red,2000)
                greengreen = tr.extract_contours(self.green,2000)

                if len(redred) != 0 and self.standBy == False:
                    self.standBy=True
                    self.get_logger().info("Ready to START")
                if len(greengreen) != 0 and self.standBy == True:
                    self.get_logger().info("START Driving")
                    self.line_motor_publisher.publish(String(data="play"))
                    self.mission_state_publisher.publish(String(data="trafficLight"))
                    self.standBy=False


                self.frame=dst

            except CvBridgeError as e:  #type:ignore
                self.get_logger().error(str(e))

    def gui_callback(self):
        if self.activate == True:
            if self.frame is not None:
                # view = self.frame.copy()
                # draw_panel(view, [f"mission: {self.mission_state}",
                #                   f"standBy: {self.standBy}"])
                # cv2.imshow('dst', view)

                cv2.imshow('red',self.red)
                cv2.imshow('green',self.green)
    
            key=cv2.waitKey(1)
            if key == ord('q'):
                self.get_logger().info('Keyboard Interrupt (SIGINT)')
                rclpy.shutdown()

    def check_mission(self, msg):
        self.mission_state = msg.data


def main(args=None):
    rclpy.init(args=args)
    node = LineTracing()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard Interrupt (SIGINT)')
    except Exception as e:
        node.get_logger().error(e)
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)

        node.destroy_node()

if __name__ == "__main__":
    main()
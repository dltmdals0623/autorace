import rclpy                                                        #type: ignore
from rclpy.qos import QoSProfile                                    #type: ignore
from rclpy.qos import ReliabilityPolicy                             #type: ignore
from rclpy.lifecycle import LifecycleNode                           #type: ignore
from rclpy.lifecycle import State, TransitionCallbackReturn         #type: ignore
from std_msgs.msg import String                                     #type: ignore
from sensor_msgs.msg import CompressedImage                         #type: ignore
from cv_bridge import CvBridge                                      #type: ignore
from geometry_msgs.msg import TwistStamped                          #type: ignore
from . import tracker as tr
import numpy as np
import cv2


R_MIN = np.array([  0,131,103])
R_MAX = np.array([179,255,209])

LIMIT_U = 0.3
LIMIT_D = 0.7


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
        super().__init__('levelCrossing')
        self.get_logger().info('Lifecycle node created.')
        self.activate = False
        self.frame=None
        self.bar_detected = False
        self.detect_count = 0
        self.bar = None
        self.mission_state = 'none'

        
    def on_configure(self, state: State):   #노드 세팅단계 전환
        self.get_logger().info('Configuring...')
        self.qos_profile = QoSProfile(depth=1) #통신 버퍼 크기 1

        self.CompressedImage = self.create_subscription(CompressedImage, '/csi_camera_1/compressed', self.img_callback, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.get_logger().info("real node mode")
        self.mission_state_publisher = self.create_lifecycle_publisher(String, '/mission_state', self.qos_profile) #미션 상태 발행
        self.create_subscription(String, '/mission_state', self.check_mission, self.qos_profile)
        self.info_publisher = self.create_publisher(String, '/mission_info', self.qos_profile)
        self.line_motor_publisher = self.create_lifecycle_publisher(String, '/line_motor_state', self.qos_profile) #라인트레이싱 상태 발행
        self.gui_timer = self.create_timer(0.03, self.gui_callback)
        
        self.cv_bridge = CvBridge()
        
        self.get_logger().info('Configuring Complete')
        return TransitionCallbackReturn.SUCCESS         #상태 전환 성공 반환

    def on_activate(self, state: State):    #노드 활성화단계 전환
        self.get_logger().info('Activating...')
        self.activate = True
        self.mission_state_publisher.on_activate(state)
        self.line_motor_publisher.on_activate(state)
        
        self.get_logger().info('Activating Complete')
        return super().on_activate(state)

    def on_deactivate(self, state: State):  #노드 비활성화단계 전환
        self.get_logger().info('Deactivating...')
        self.activate = False
        self.mission_state_publisher.on_deactivate(state)
        self.line_motor_publisher.on_deactivate(state)
        cv2.destroyAllWindows()
        
        self.get_logger().info('Deactivating Complete')
        return super().on_deactivate(state)
        
    def on_cleanup(self, state: State):     #노드 초기화단계 전환
        self.get_logger().info('CleanUp...')
        self.destroy_timer(self.gui_timer)
        self.destroy_publisher(self.mission_state_publisher)
        self.destroy_publisher(self.line_motor_publisher)
        
        self.get_logger().info('CleanUp Complete')
        return super().on_cleanup(state)
    
    def on_shutdown(self, state: State):    #노드 종료단계 전환
        self.get_logger().info('Shutdowning...')
        self.activate = False
        self.destroy_publisher(self.mission_state_publisher)
        self.destroy_publisher(self.line_motor_publisher)
        
        cv2.destroyAllWindows()
        self.get_logger().info('Shutdowning Complete')
        return super().on_shutdown(state)




    def img_callback(self, img):
        if self.activate == True:
            self.info_publisher.publish(String(data=f"levelCrossing:bar={self.bar_detected} cnt={self.detect_count}"))

            try:
                src = self.cv_bridge.compressed_imgmsg_to_cv2(img, "bgr8")

                cam_h, cam_w = src.shape[:2]
                dst = cv2.GaussianBlur(src,(0,0),2)
                hsv = cv2.cvtColor(dst,cv2.COLOR_BGR2HSV)
                hsv[:int(cam_h*LIMIT_U), :] = (0,0,0)
                hsv[int(cam_h*LIMIT_D):, :] = (0,0,0)

                self.bar = cv2.bitwise_or(cv2.inRange(hsv, R_MIN, np.array([R_MIN[0]+5,R_MAX[1],R_MAX[2]])),
                                          cv2.inRange(hsv, np.array([R_MAX[0]-10,R_MIN[1],R_MIN[2]]), R_MAX))
                conts = tr.extract_contours(self.bar,1000)

                hulls = []
                if conts:
                    for c in tr.sort_contour_area(conts):
                        hulls.append(cv2.convexHull(c))

                cx,cy=[],[]
                if len(hulls) > 0:
                    for h in hulls:
                        dst, c = tr.overlay_contours(dst, [h], -1, (127,127,255))
                        cx.append(c[0])
                        cy.append(c[1])

                idx = sorted(range(len(cx)), key = lambda k: abs(cam_w//2 - cx[k]))
                if len(idx) >= 2:
                    x1, x2 = cx[idx[0]], cx[idx[1]]
                    xdiff = abs(x1 - x2)
                    self.get_logger().info(f'xdiff: {xdiff}')
                    if xdiff >= 100:
                        if self.bar_detected == False:
                            self.bar_detected = True
                            self.get_logger().info("bar detected")
                            msg = String()
                            msg.data = 'stop'
                            self.line_motor_publisher.publish(msg)
                            self.detect_count = 0
                    elif self.bar_detected == True:
                        if self.detect_count == 9:
                            self.bar_detected = False
                            self.get_logger().info("bar undetected")
                            self.line_motor_publisher.publish(String(data="play"))
                            self.mission_state_publisher.publish(String(data="levelCrossing"))
                        else:
                            self.detect_count += 1

                    cv2.circle(dst, (x1, cy[idx[0]]), 5, (0, 255,  0), -1)
                    cv2.circle(dst, (x2, cy[idx[1]]), 5, (0, 255,  0), -1)

                elif self.bar_detected == True:
                    if self.detect_count == 9:
                        self.bar_detected = False
                        self.get_logger().info("bar undetected")
                        self.line_motor_publisher.publish(String(data="play"))
                        self.mission_state_publisher.publish(String(data="levelCrossing"))
                    else:
                        self.detect_count += 1

                self.frame=dst


            except Exception as e:
                self.get_logger().error(str(e))

    def gui_callback(self):
        if self.activate == True:
            if self.frame is not None:
                # view = self.frame.copy()
                # draw_panel(view, [f"mission: {self.mission_state}",
                #                   f"bar_detected: {self.bar_detected}",
                #                   f"detect_count: {self.detect_count}"])
                # cv2.imshow('dst', view)
                cv2.imshow('bar', self.bar)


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
        node.get_logger().error(str(e))
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()

if __name__ == "__main__":
    main()
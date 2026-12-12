import rclpy                                                        #type: ignore
from rclpy.qos import QoSProfile                                    #type: ignore
from rclpy.lifecycle import LifecycleNode                           #type: ignore
from rclpy.lifecycle import State, TransitionCallbackReturn         #type: ignore
from std_msgs.msg import String                                     #type: ignore
from sensor_msgs.msg import CompressedImage                         #type: ignore
from cv_bridge import CvBridge                                      #type: ignore
from geometry_msgs.msg import TwistStamped                          #type: ignore
from . import tracker as tr
import numpy as np
import cv2


R_MIN = np.array([  20, 75, 144])
R_MAX = np.array([  31, 241, 255])

LIMIT_U = 0.7
LIMIT_D = 0.99

class LineTracing(LifecycleNode):   #라이프사이클 노드 정의
    def __init__(self):             #노드 초기화
        super().__init__('lineTracing')
        self.get_logger().info('Lifecycle node created.')
        self.activate = False
        self.frame=None
        self.bar_detected = False
        self.detect_count = 0
        
    def on_configure(self, state: State):   #노드 세팅단계 전환
        self.get_logger().info('Configuring...')
        self.qos_profile = QoSProfile(depth=1) #통신 버퍼 크기 1

        self.CompressedImage = self.create_subscription(CompressedImage, '/csi_camera_1/compressed', self.img_callback, self.qos_profile)    #카메라 이미지 구독
        self.get_logger().info("real node mode")
        self.line_motor_publisher = self.create_lifecycle_publisher(String, '/line_motor_state', self.qos_profile)     #라인트레이싱 상태 구독
        self.gui_timer = self.create_timer(0.03, self.gui_callback)
        
        self.cv_bridge = CvBridge()
        
        self.get_logger().info('Configuring Complete')
        return TransitionCallbackReturn.SUCCESS         #상태 전환 성공 반환

    def on_activate(self, state: State):    #노드 활성화단계 전환
        self.get_logger().info('Activating...')
        self.activate = True
        self.line_motor_publisher.on_activate(state)
        
        self.get_logger().info('Activating Complete')
        return super().on_activate(state)

    def on_deactivate(self, state: State):  #노드 비활성화단계 전환
        self.get_logger().info('Deactivating...')
        self.drive(0,0)

        self.activate = False
        self.line_motor_publisher.on_deactivate(state)
        cv2.destroyAllWindows()
        self.tb_on = False
        
        self.get_logger().info('Deactivating Complete')
        return super().on_deactivate(state)
        
    def on_cleanup(self, state: State):     #노드 초기화단계 전환
        self.get_logger().info('CleanUp...')
        self.destroy_timer(self.gui_timer)
        self.destroy_publisher(self.line_motor_publisher)
        
        self.get_logger().info('CleanUp Complete')
        return super().on_cleanup(state)
    
    def on_shutdown(self, state: State):    #노드 종료단계 전환
        self.get_logger().info('Shutdowning...')
        self.activate = False
        self.destroy_publisher(self.cmd_vel_publisher)
        
        cv2.destroyAllWindows()
        self.get_logger().info('Shutdowning Complete')
        return super().on_shutdown(state)




    def img_callback(self, img):
        if self.activate == True:
            try:
                src = self.cv_bridge.compressed_imgmsg_to_cv2(img, "bgr8")

                cam_h, cam_w = src.shape[:2]
                dst = cv2.GaussianBlur(src,(0,0),2)
                hsv = cv2.cvtColor(dst,cv2.COLOR_BGR2HSV)
                hsv[:int(cam_h*LIMIT_U), :] = (0,0,0)
                hsv[int(cam_h*LIMIT_D):, :] = (0,0,0)
                self.frame=dst

                self.bar = cv2.inRange(hsv, R_MIN, R_MAX)
                conts = tr.extract_contours(self.lineL,3000)

                hulls = None
                if conts: hulls = cv2.convexHull(tr.sort_contour_area(conts))

                cx,cy=[],[]
                if len(hulls) > 0:
                    for h in hulls:
                        c = tr.cal_contour_moment_point(h)
                        cx.append(c[0])
                        cy.append(c[1])

                idx = range(len(cx)).sort(key = lambda k: abs(cam_w//2 - cx[k]))
                if len(idx) >= 2:
                    x1, x2 = cx[idx[0]], cx[idx[1]]
                    if abs(x1 - x2) >= 40:
                        self.bar_detected = True
                        msg = String()
                        msg.data = 'stop'
                        self.line_motor_publisher.publish(msg)
                        self.detect_count = 0
                    elif self.bar_detected == True:
                        if self.detect_count == 9:
                            self.bar_detected = False
                            msg = String()
                            msg.data = 'play'
                            self.line_motor_publisher.publish(msg)
                        else:
                            self.detect_count += 1

                    cv2.circle(src, (x1, cy[idx[0]]), 3, (0, 255,  0), -1)
                    cv2.circle(src, (x2, cy[idx[1]]), 3, (0, 255,  0), -1)

                elif self.bar_detected == True:
                    if self.detect_count == 9:
                        self.bar_detected = False
                        msg = String()
                        msg.data = 'play'
                        self.line_motor_publisher.publish(msg)
                    else:
                        self.detect_count += 1
                    cv2.circle(src, (cx[idx[0]], cy[idx[0]]), 3, (0, 255,255), -1)
                    cv2.circle(src, (cx[idx[1]], cy[idx[1]]), 3, (0, 255,255), -1)
                cv2.circle(src, (cx[idx[2]], cy[idx[2]]), 3, (0, 255,255), -1)
                cv2.circle(src, (cx[idx[3]], cy[idx[3]]), 3, (0, 255,255), -1)


            except Exception as e:
                self.get_logger().error(str(e))







    def gui_callback(self):
            if self.activate == True:
                if self.frame is not None:
                    cv2.imshow('dst',self.frame)
                    cv2.imshow('bar',self.bar)

                key=cv2.waitKey(1)
                if key == ord('q'):
                    self.drive(0,0)
                    self.get_logger().info('Keyboard Interrupt (SIGINT)')
                    rclpy.shutdown()


    def check_direction(self, msg):
        self.direction = msg.data
        self.get_logger().info(f'/direction: {msg.data}')
    
    def check_line(self, msg):
        self.line = msg.data
        self.drive(0,0)
        self.get_logger().info(f'/line_motor_state: {msg.data}')
    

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
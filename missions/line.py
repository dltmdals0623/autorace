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


Y_MIN = np.array([  20, 75, 144])
Y_MAX = np.array([  31, 241, 255])

W_MIN = np.array([  0, 0, 181])
W_MAX = np.array([  180, 40, 255])

LIMIT_U = 0.7
LIMIT_D = 0.99


class LineTracing(LifecycleNode):   #라이프사이클 노드 정의
    def __init__(self):             #노드 초기화
        super().__init__('lineTracing')
        self.get_logger().info('Lifecycle node created.')
        self.activate = False
        self.frame=None
        
    def on_configure(self, state: State):   #노드 세팅단계 전환
        self.get_logger().info('Configuring...')
        self.qos_profile = QoSProfile(depth=1) #통신 버퍼 크기 1

        self.CompressedImage = self.create_subscription(CompressedImage, '/csi_camera_1/compressed', self.img_callback, self.qos_profile)    #카메라 이미지 구독
        self.get_logger().info("real node mode")
        self.direction_subscriber = self.create_subscription(String, '/direction', self.check_direction, self.qos_profile)         #추적할 라인 방향 구독
        self.line_motor_subscriber = self.create_subscription(String, '/line_motor_state', self.check_line, self.qos_profile)     #라인트레이싱 상태 구독
        self.cmd_vel_publisher = self.create_lifecycle_publisher(TwistStamped, '/cmd_vel', self.qos_profile)                                #모터 제어 발행
        self.gui_timer = self.create_timer(0.03, self.gui_callback)
        
        self.cv_bridge = CvBridge()

        self.direction = 'both'
        self.line = 'stop'
        self.lineL,self.lineR = None,None
        
        self.get_logger().info('Configuring Complete')
        return TransitionCallbackReturn.SUCCESS         #상태 전환 성공 반환

    def on_activate(self, state: State):    #노드 활성화단계 전환
        self.get_logger().info('Activating...')
        self.activate = True
        self.cmd_vel_publisher.on_activate(state)
        
        self.get_logger().info('Activating Complete')
        return super().on_activate(state)

    def on_deactivate(self, state: State):  #노드 비활성화단계 전환
        self.get_logger().info('Deactivating...')
        self.drive(0,0)

        self.activate = False
        self.cmd_vel_publisher.on_deactivate(state)
        cv2.destroyAllWindows()
        
        self.get_logger().info('Deactivating Complete')
        return super().on_deactivate(state)
        
    def on_cleanup(self, state: State):     #노드 초기화단계 전환
        self.get_logger().info('CleanUp...')
        self.destroy_timer(self.gui_timer)
        self.destroy_publisher(self.cmd_vel_publisher)
        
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
        if self.activate == True and self.line == 'play':
            try:
                src = self.cv_bridge.compressed_imgmsg_to_cv2(img, "bgr8")

                cam_h, cam_w = src.shape[:2]
                dst = cv2.GaussianBlur(src,(0,0),2)
                hsv = cv2.cvtColor(dst,cv2.COLOR_BGR2HSV)
                hsv[:int(cam_h*LIMIT_U), :] = (0,0,0)
                hsv[int(cam_h*LIMIT_D):, :] = (0,0,0)
                self.frame=dst

                self.lineL = cv2.inRange(hsv, Y_MIN, Y_MAX)
                self.lineR = cv2.bitwise_and(cv2.inRange(hsv, W_MIN, W_MAX), cv2.bitwise_not(self.lineL))
                self.lineL[:, int(cam_w-cam_w//2.3):] = 0
                self.lineR[:, :int(cam_w//2.3)] = 0
                contL = tr.extract_contours(self.lineL,1000)
                contR = tr.extract_contours(self.lineR,1000)

                hullL,hullR = None,None
                if contL: hullL = cv2.convexHull(tr.sort_contour_area(contL)[0])
                if contR: hullR = cv2.convexHull(tr.sort_contour_area(contR)[0])

                lane_half = cam_w//2 - 200

                ptL, ptR = None, None
                if hullL is not None:
                    x, y = tr.cal_contour_moment_point(hullL)
                    ptL = (x, y)
                if hullR is not None:
                    x, y = tr.cal_contour_moment_point(hullR)
                    ptR = (x, y)

                if self.direction == 'left':
                    use_L, use_R = True, False
                elif self.direction == 'right':
                    use_L, use_R = False, True
                else:
                    use_L, use_R = True, True

                tgt_pt = None
                if use_L and use_R and ptL is not None and ptR is not None:
                    center = (ptL[0] + ptR[0]) / 2
                    tgt_pt = (int(center), int((ptL[1] + ptR[1]) / 2))
                elif use_L and ptL is not None:
                    center = ptL[0] + lane_half
                    tgt_pt = (int(center), ptL[1])
                elif use_R and ptR is not None:
                    center = ptR[0] - lane_half
                    tgt_pt = (int(center), ptR[1])
                else:
                    center = -1

                self.cal_offset(center)

                cv2.line(dst, (200, int(cam_h*LIMIT_U)), (200, cam_h), (  0,255,255),1)
                cv2.line(dst, (cam_w-200, int(cam_h*LIMIT_U)), (cam_w-200, cam_h), (255,255,255),1)
                cv2.line(dst, (0, int(cam_h*LIMIT_U)), (cam_w, int(cam_h*LIMIT_U)), (0,0,255),1)

                if hullL is not None: cv2.drawContours(dst, [hullL], -1, (  0,255,255), 2)
                if hullR is not None: cv2.drawContours(dst, [hullR], -1, (255,255,255), 2)

                if tgt_pt is not None:
                    cv2.circle(dst, tgt_pt, 8, (0,0,255), -1)
                    cv2.line(dst, (cam_w//2,cam_h), tgt_pt, (0,0,255), 3)

                cv2.line(dst, (cam_w//2, int(cam_h*LIMIT_U)), (cam_w//2, cam_h), (255,0,0), 2)

            except Exception as e:
                self.get_logger().error(str(e))

    def gui_callback(self):
        if self.activate == True:
            if self.frame is not None:
                cv2.imshow('dst',self.frame)
                cv2.imshow('white',self.lineR)
                cv2.imshow('yellow',self.lineL)

            key=cv2.waitKey(1)
            if key == ord('q'):
                self.drive(0,0)
                self.get_logger().info('Keyboard Interrupt (SIGINT)')
                rclpy.shutdown()

    def cal_offset(self, center):
        lin, ang = 0.0, 0.0
        try:
            if center != -1:
                half_w = (self.frame.shape[1] / 2) if self.frame is not None else 320.0
                offset = (half_w - center) / 300.0
                offset = max(min((offset*abs(offset)**1.7)*3, 1.0), -1.0)
                # offset = int((offset*abs(offset)**1.7)*3)
                lin = max(0.01, 0.15 - abs(offset) / 10)
                ang = float(offset/2)

        except Exception as e:
            self.get_logger().error(str(e))
            lin, ang = 0.0, 0.0
        finally:
            self.drive(lin,ang)

    def drive(self,lin,ang):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'

        msg.twist.linear.x = float(max(-0.22, min(0.22, lin)))
        msg.twist.linear.y = 0.0
        msg.twist.linear.z = 0.0
        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = float(max(-2.84, min(2.84, ang)))
        self.get_logger().info(f'Ang: {ang:.2f}\tLin: {lin:.2f} Dir: {self.direction}')
        self.cmd_vel_publisher.publish(msg)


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
    node.trigger_configure()
    node.trigger_activate()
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

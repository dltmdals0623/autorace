import threading
from rclpy.executors import SingleThreadedExecutor                  #type: ignore
import rclpy                                                        #type: ignore
from rclpy.qos import QoSProfile                                    #type: ignore
from rclpy.lifecycle import LifecycleNode                           #type: ignore
from rclpy.lifecycle import State, TransitionCallbackReturn         #type: ignore
from std_msgs.msg import String                                     #type: ignore
from sensor_msgs.msg import CompressedImage                         #type: ignore
from cv_bridge import CvBridge, CvBridgeError                       #type: ignore
from geometry_msgs.msg import TwistStamped                          #type: ignore
import tracker as tr
import numpy as np
import cv2
from rclpy.lifecycle import Node, State, TransitionCallbackReturn   #type: ignore


Y_MIN = np.array([  15, 50, 40])
Y_MAX = np.array([  60, 180, 204])

W_MIN = np.array([  25, 130, 164])
W_MAX = np.array([  25, 130, 164])

LIMIT_U = 0.5


class LineTracing(LifecycleNode):   #라이프사이클 노드 정의
    def __init__(self):             #노드 초기화
        super().__init__('lineTracing')
        self.get_logger().info('Lifecycle node created.')
        self.activate = False 
        self.latest_dst = None                 # 추가
        self.frame_lock = threading.Lock()     # 추가

    def on_configure(self, state: State):   #노드 세팅단계 전환
        self.get_logger().info('Configuring...')
        self.qos_profile = QoSProfile(depth=10) #통신 버퍼 크기 10

        self.twist_stamped = TwistStamped()

        self.CompressedImage = self.create_subscription(CompressedImage, '/csi_camera_1/compressed', self.img_callback, self.qos_profile)    #카메라 이미지 구독
        self.get_logger().info("real node mode")
        self.direction_subscriber = self.create_subscription(String, '/direction', self.check_direction, self.qos_profile)         #추적할 라인 방향 구독
        self.line_motor_subscriber = self.create_subscription(String, '/line_motor_state', self.check_line, self.qos_profile)     #라인트레이싱 상태 구독
        self.cmd_vel_publisher = self.create_lifecycle_publisher(TwistStamped, '/cmd_vel', self.qos_profile)                                #모터 제어 발행
        
        self.cv_bridge = CvBridge()
        self.direction = 'both'
        self.line = 'stop'
        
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
        self.activate = False
        self.cmd_vel_publisher.on_deactivate(state)
        with self.frame_lock:
            self.latest_dst = None

        self.get_logger().info('Deactivating Complete')
        return super().on_deactivate(state)
        
    def on_cleanup(self, state: State):     #노드 초기화단계 전환
        self.get_logger().info('CleanUp...')
        self.destroy_publisher(self.cmd_vel_publisher)
        
        self.get_logger().info('CleanUp Complete')
        return super().on_cleanup(state)
    
    def on_shutdown(self, state: State):    #노드 종료단계 전환
        self.get_logger().info('Shutdowning...')
        self.activate = False
        self.destroy_publisher(self.cmd_vel_publisher)
        with self.frame_lock:
            self.latest_dst = None
        
        self.get_logger().info('Shutdowning Complete')
        return super().on_shutdown(state)

    def img_callback(self, img):
        if self.activate == True and self.line == 'play':
            try:
                src = self.cv_bridge.compressed_imgmsg_to_cv2(img, "bgr8")
                print('\rCamera is ON',end=' | ')
                cam_h, cam_w = src.shape[:2]
                dst = cv2.GaussianBlur(src,(0,0),2)
                hsv = cv2.cvtColor(dst,cv2.COLOR_BGR2HSV)
                hsv[:int(cam_h*LIMIT_U), :] = (0,0,0)

                lineL = cv2.inRange(hsv, Y_MIN, Y_MAX)
                lineR = cv2.inRange(hsv, W_MIN, W_MAX)
                contL = tr.extract_contours(lineL,1000)
                contR = tr.extract_contours(lineR,1000)

                hullL,hullR = None,None
                if contL: hullL = cv2.convexHull(contL[0])
                if contR: hullR = cv2.convexHull(contR[0])

                if self.direction == 'left':
                    if hullL is None: center=-1
                    else: center = tr.cal_contour_moment_point(hullL)[0] +160
                else:
                    if hullR is None: center=-1
                    else: center = tr.cal_contour_moment_point(hullR)[0] -160
                print(center,end=' | ')

                self.drive(center)

                cv2.line(dst, (160, int(cam_h*LIMIT_U)), (160, cam_h), (  0,255,255),3)
                cv2.line(dst, (480, int(cam_h*LIMIT_U)), (480, cam_h), (255,255,255),3)
                cv2.line(dst, (0, int(cam_h*LIMIT_U)), (cam_w, int(cam_h*LIMIT_U)), (0,0,255),3)

                with self.frame_lock:
                    self.latest_dst = dst

            except CvBridgeError as e:  #type:ignore
                self.get_logger().error(str(e))

    def drive(self, center):
        if center != -1:
            try:
                offset = (320-center)/200
                self.twist_stamped.twist.angular.z = min(max(offset,-2),2)
                self.twist_stamped.twist.linear.x = 0.18-(offset/10)
                self.cmd_vel_publisher.publish(self.twist_stamped)
                self.get_logger().info(f'Ang: {min(max(offset,-2),2)}\tLin: {0.18-(offset/10)}')
            except Exception as e:
                self.get_logger().error(str(e))
                self.twist_stamped.twist.angular.z = 0.0
                self.twist_stamped.twist.linear.x = 0.0
            finally:
                self.cmd_vel_publisher.publish(self.twist_stamped)

    def check_direction(self, msg):
        self.direction = msg.data
        self.get_logger().info(f'/direction: {msg.data}')

    def check_line(self, msg):
            self.line = msg.data
            self.get_logger().info(f'/line_motor_state: {msg.data}')

    def get_frame(self):
        with self.frame_lock:
            return None if self.latest_dst is None else self.latest_dst.copy()



def main(args=None):
    rclpy.init(args=args)
    node = LineTracing()

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()                      # ROS는 별도 스레드에서 spin

    try:
        while rclpy.ok():                    # 메인 스레드: 화면 표시
            frame = node.get_frame()
            if frame is not None:
                cv2.imshow('dst', frame)
            else:
                cv2.destroyWindow('dst') if cv2.getWindowProperty('dst', cv2.WND_PROP_VISIBLE) >= 1 else None
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard Interrupt (SIGINT)')
    finally:
        cv2.destroyAllWindows()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
import time
import rclpy                                                    #type: ignore
from rclpy.qos import QoSProfile                                #type: ignore
from rclpy.qos import ReliabilityPolicy                         #type: ignore
from rclpy.lifecycle import LifecycleNode                       #type: ignore
from rclpy.lifecycle import State, TransitionCallbackReturn     #type: ignore
from std_msgs.msg import String                                 #type: ignore
from sensor_msgs.msg import CompressedImage                     #type: ignore
from cv_bridge import CvBridge                                  #type: ignore
from geometry_msgs.msg import TwistStamped                      #type: ignore
from . import tracker as tr
import numpy as np
import cv2


Y_MIN = np.array([  22, 70, 144])
Y_MAX = np.array([  33, 255, 255])

W_MIN = np.array([  0, 0, 185])
W_MAX = np.array([  180, 50, 255])

# 주행 튜닝 기본값 (트랙바로 실시간 조정)
OFFSET_DIV = 300.0   # offset = (half_w - center) / OFFSET_DIV
LIN_BASE   = 0.15    # lin = max(0.01, LIN_BASE - abs(offset) / LIN_DIV)
LIN_DIV    = 10.0
ANG_DIV    = 1.5     # ang = offset / ANG_DIV
TB_WIN     = 'tuning'
LOST_HOLD  = 0.5 

LIMIT_U = 0.8
LIMIT_D = 1.00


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
        super().__init__('lineTracing')
        self.get_logger().info('Lifecycle node created.')
        self.activate = False
        self.frame=None
        self.tb_on = False
        self.p = dict(offset_div=OFFSET_DIV, lin_base=LIN_BASE, lin_div=LIN_DIV, ang_div=ANG_DIV)
        self.mission_state = 'none'
        self.missions = {}
        self.lin, self.ang = 0.0, 0.0
        self.last_seen = 0.0



        
    def on_configure(self, state: State):   #노드 세팅단계 전환
        self.get_logger().info('Configuring...')
        self.qos_profile = QoSProfile(depth=1) #통신 버퍼 크기 1

        self.cam_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.CompressedImage = self.create_subscription(CompressedImage, '/csi_camera_1/compressed', self.img_callback, self.cam_qos)    #카메라 이미지 구독
        self.get_logger().info("real node mode")
        self.direction_subscriber = self.create_subscription(String, '/direction', self.check_direction, self.qos_profile)         #추적할 라인 방향 구독
        self.mission_state_publisher = self.create_lifecycle_publisher(String, '/mission_state', self.qos_profile) #미션 상태 발행
        self.create_subscription(String, '/mission_state', self.check_mission, self.qos_profile)
        self.create_subscription(String, '/mission_info', self.check_info, self.qos_profile)

        self.line_motor_subscriber = self.create_subscription(String, '/line_motor_state', self.check_line, self.qos_profile)     #라인트레이싱 상태 구독
        self.cmd_vel_publisher = self.create_lifecycle_publisher(TwistStamped, '/cmd_vel', self.qos_profile)                                #모터 제어 발행
        self.gui_timer = self.create_timer(0.03, self.gui_callback)
        
        self.cv_bridge = CvBridge()

        self.direction = 'left'
        self.line = 'stop'
        self.lineL,self.lineR = None,None
        
        self.get_logger().info('Configuring Complete')
        return TransitionCallbackReturn.SUCCESS         #상태 전환 성공 반환

    def on_activate(self, state: State):    #노드 활성화단계 전환
        self.get_logger().info('Activating...')
        self.activate = True
        self.cmd_vel_publisher.on_activate(state)
        self.mission_state_publisher.on_activate(state)

        self.get_logger().info('Activating Complete')
        return super().on_activate(state)

    def on_deactivate(self, state: State):  #노드 비활성화단계 전환
        self.get_logger().info('Deactivating...')
        self.drive(0,0)

        self.activate = False
        self.cmd_vel_publisher.on_deactivate(state)
        self.mission_state_publisher.on_deactivate(state)
        
        cv2.destroyAllWindows()
        self.tb_on = False
        
        self.get_logger().info('Deactivating Complete')
        return super().on_deactivate(state)
        
    def on_cleanup(self, state: State):     #노드 초기화단계 전환
        self.get_logger().info('CleanUp...')
        self.drive(0,0)
        self.destroy_timer(self.gui_timer)
        self.destroy_publisher(self.cmd_vel_publisher)
        self.destroy_publisher(self.mission_state_publisher)
        
        self.get_logger().info('CleanUp Complete')
        return super().on_cleanup(state)
    
    def on_shutdown(self, state: State):    #노드 종료단계 전환
        self.get_logger().info('Shutdowning...')
        self.drive(0,0)
        self.activate = False
        self.destroy_publisher(self.cmd_vel_publisher)
        self.destroy_publisher(self.mission_state_publisher)
        
        cv2.destroyAllWindows()
        self.get_logger().info('Shutdowning Complete')
        return super().on_shutdown(state)

    def img_callback(self, img):
        if self.activate == True and self.line == 'play':
            try:
                src = self.cv_bridge.compressed_imgmsg_to_cv2(img, "bgr8")

                cam_h, cam_w = src.shape[:2]
                dst = cv2.GaussianBlur(src,(3,3),0)
                hsv = cv2.cvtColor(dst,cv2.COLOR_BGR2HSV)
                hsv[:int(cam_h*LIMIT_U), :] = (0,0,0)
                hsv[int(cam_h*LIMIT_D):, :] = (0,0,0)
                self.frame=dst

                self.lineL = cv2.inRange(hsv, Y_MIN, Y_MAX)
                self.lineR = cv2.bitwise_and(cv2.inRange(hsv, W_MIN, W_MAX), cv2.bitwise_not(self.lineL))
                self.lineL[:, int(cam_w-cam_w//2):] = 0
                self.lineR[:, :int(cam_w//2)] = 0
                contL = tr.extract_contours(self.lineL,300)
                contR = tr.extract_contours(self.lineR,300)

                hullL,hullR = None,None
                # if contL: hullL = contL
                # if contR: hullR = contR
                if contL: hullL = cv2.convexHull(tr.sort_contour_area(contL)[0])
                if contR: hullR = cv2.convexHull(tr.sort_contour_area(contR)[0])

                lane_half = 220

                ptL, ptR = None, None
                if hullL is not None:
                    x, y = tr.cal_contour_moment_point(hullL)
                    ptL = (x, y)
                if hullR is not None:
                    x, y = tr.cal_contour_moment_point(hullR)
                    ptR = (x, y)

                if self.direction == 'left':
                    use_L, use_R = True, False
                    # use_L, use_R = True, hullL is None
                elif self.direction == 'right':
                    use_L, use_R = hullR is None, True 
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

                cv2.line(dst, (100, int(cam_h*LIMIT_U)), (100, cam_h), (  0,255,255),1)
                cv2.line(dst, (cam_w-100, int(cam_h*LIMIT_U)), (cam_w-100, cam_h), (255,255,255),1)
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
                view = self.frame.copy()
                draw_panel(view, [
                    f"last mission: {self.mission_state}",
                    f"traffic: {self.mission_text('traffic')}",
                    f"crossing: {self.mission_text('levelCrossing')}",
                    f"intersection: {self.mission_text('intersection')}",
                    f"line: {self.line}  dir: {self.direction}",
                    f"offset_div: {self.p['offset_div']:.0f}",
                    f"lin_base: {self.p['lin_base']:.2f}",
                    f"lin_div: {self.p['lin_div']:.1f}",
                    f"ang_div: {self.p['ang_div']:.1f}",
                    f"lin: {self.lin:.2f}  ang: {self.ang:.2f}",
                ])
                cv2.imshow('dst', view)

            # line == play 일 때만 트랙바 창 표시
            if self.line == 'play':
                if not self.tb_on:
                    self.create_trackbars()
                self.draw_tuning_panel()
            elif self.tb_on:
                self.close_trackbars()

            key=cv2.waitKey(1)
            if key == ord('q'):
                self.drive(0,0)
                self.get_logger().info('Keyboard Interrupt (SIGINT)')
                rclpy.shutdown()


    def create_trackbars(self):
        cv2.namedWindow(TB_WIN, cv2.WINDOW_AUTOSIZE)
        # (이름, 현재값, 최대값, 배율)  실제값 = 슬라이더값 * 배율
        specs = [
            ('offset_div x1',    self.p['offset_div'],1000, 1.0,  'offset_div', 50.0), # 마지막: 실제값 최소
            ('lin_base x0.01',   self.p['lin_base'] / 0.01,   22, 0.01, 'lin_base',    0.0),
            ('lin_div x0.5',     self.p['lin_div'] / 0.5,    100, 0.5,  'lin_div',     1.0),
            ('ang_div x0.1',     self.p['ang_div'] / 0.1,    100, 0.1,  'ang_div',     0.5),
        ]
        for name, init, vmax, scale, key, vmin in specs:
            cv2.createTrackbar(name, TB_WIN, int(round(init)), vmax, self.make_tb_cb(key, scale, vmin))
        self.tb_on = True

    def make_tb_cb(self, key, scale, vmin):
        def cb(v):
            self.p[key] = max(v * scale, vmin)   # vmin: 실제 단위의 최소값(0 나눗셈 방지)
        return cb

    def draw_tuning_panel(self):
        img = np.zeros((130, 420, 3), np.uint8)
        lines = [
            f"offset=(half_w-center)/{self.p['offset_div']:.0f}",
            f"lin=max(0.01, {self.p['lin_base']:.2f}-|offset|/{self.p['lin_div']:.1f})",
            f"ang=offset/{self.p['ang_div']:.1f}",
            "q: quit",
        ]
        for i, t in enumerate(lines):
            cv2.putText(img, t, (10, 28 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(TB_WIN, img)

    def close_trackbars(self):
        try:
            cv2.destroyWindow(TB_WIN)
        except cv2.error:
            pass
        self.tb_on = False

    def cal_offset(self, center):
        lin, ang = 0.0, 0.0
        try:
            if center != -1:
                self.last_seen = time.monotonic()
                half_w = (self.frame.shape[1] / 2) if self.frame is not None else 320.0
                offset = (half_w - center) / max(self.p['offset_div'], 1.0)
                offset = max(min(offset, 1.0), -1.0)
                lin = max(0.01, self.p['lin_base'] - abs(offset) / max(self.p['lin_div'], 0.1))
                ang = float(offset / max(self.p['ang_div'], 0.1))
            elif time.monotonic() - self.last_seen < LOST_HOLD:
                lin, ang = self.lin, self.ang

        except Exception as e:
            self.get_logger().error(str(e))
            lin, ang = 0.0, 0.0
        finally:
            self.drive(lin,ang)


    def drive(self,lin,ang):
        self.lin, self.ang = lin, ang
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'

        msg.twist.linear.x = float(max(-0.22, min(0.22, lin)))
        msg.twist.linear.y = 0.0
        msg.twist.linear.z = 0.0
        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = float(max(-2.84, min(2.84, ang)))
        # self.get_logger().info(f'Ang: {ang:.2f}\tLin: {lin:.2f} Dir: {self.direction}')
        self.cmd_vel_publisher.publish(msg)


    def check_direction(self, msg):
        self.direction = msg.data
        self.get_logger().info(f'/direction: {msg.data}')

    def check_line(self, msg):
            self.line = msg.data
            # self.drive(0,0)
            self.get_logger().info(f'/line_motor_state: {msg.data}')

    def check_mission(self, msg):
        self.mission_state = msg.data

    def check_info(self, msg):
        name, _, text = msg.data.partition(':')
        self.missions[name] = (text, time.time())

    def mission_text(self, name):
        v = self.missions.get(name)
        if v is None:
            return '-'
        return v[0] if time.time() - v[1] < 1.0 else f"{v[0]} (idle)"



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
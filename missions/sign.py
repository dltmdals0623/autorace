import rclpy                                                        #type: ignore
from rclpy.qos import QoSProfile                                    #type: ignore
from rclpy.lifecycle import LifecycleNode                           #type: ignore
from rclpy.lifecycle import State, TransitionCallbackReturn         #type: ignore
from std_msgs.msg import String                                     #type: ignore
from sensor_msgs.msg import CompressedImage                         #type: ignore
from cv_bridge import CvBridge                                      #type: ignore
from . import tracker as tr
import numpy as np
import cv2
from collections import deque, Counter


SIZE = 200
VIEW = 360
GREEN, RED, YELLOW = (0, 255, 0), (0, 0, 255), (0, 255, 255)
MIN_B = np.array([104, 135, 88])
MAX_B = np.array([120, 255, 255])
R_MIN = np.array([160, 58, 136])
R_MAX = np.array([171, 255, 200])
VOTE_N = 7
VOTE_OK = 5
MISS_N=8

SIGN_TO_DIRECTION = {'RIGHT': 'right', 'LEFT': 'left'}

def detect_sign(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, MIN_B,MAX_B)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    rects = tr.extract_rects(mask, min_area=500, min_w=40, min_h=40)
    # rects = [r for r in rects if 0.8 < r[2] / r[3] < 1.25]
    rects = tr.sort_rect_size(rects)
    return [rects[0],mask] if rects else [None,mask]


def crop_sign(frame, rect):
    x, y, w, h = rect
    return cv2.resize(frame[y:y + h, x:x + w], (SIZE, SIZE))


def arrow_mask(roi):
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 120), (180, 150, 255))
    circle = np.zeros((SIZE, SIZE), np.uint8)
    cv2.circle(circle, (SIZE // 2, SIZE // 2), int(SIZE * 0.42), 255, -1)
    return cv2.bitwise_and(white, circle)


# ---------------------------------------------------------------- 좌/우 구별
def by_centroid(roi):
    half = SIZE // 2
    vis = (roi * 0.45).astype(np.uint8)
    mask = arrow_mask(roi)
    vis[mask > 0] = (255, 255, 255)
    cv2.line(vis, (half, 0), (half, SIZE), YELLOW, 1)
    cv2.line(vis, (0, half), (SIZE, half), YELLOW, 1)

    lower = mask[half:, :]
    cnts = tr.sort_contour_area(tr.extract_contours(lower, min_area=50))
    if not cnts:
        return None, vis
    cv2.drawContours(vis[half:, :], [cnts[0]], -1, GREEN, 2)
    cx, cy = tr.cal_contour_moment_point(cnts[0])
    cx, cy = int(cx), int(cy)
    cv2.circle(vis, (cx, cy + half), 6, RED, -1)
    cv2.arrowedLine(vis, (half, cy + half), (cx, cy + half), RED, 2)
    return ("RIGHT" if cx < half else "LEFT"), vis


class interSection(LifecycleNode):  #라이프사이클 노드 정의
    def __init__(self):             #노드 초기화
        super().__init__('interSection')
        self.get_logger().info('Lifecycle node created.')
        self.activate = False
        self.sign_detected=False
        self.red_detected=False
        self.canvas = None
        self.panel = None
        self.line = False
        self.sent=0
        self.votes = deque(maxlen=VOTE_N)

    def on_configure(self, state: State):   #노드 세팅단계 전환
        self.get_logger().info('Configuring...')
        self.qos_profile = QoSProfile(depth=1)

        self.CompressedImage = self.create_subscription(CompressedImage, '/csi_camera_1/compressed', self.img_callback, self.qos_profile)    #카메라 이미지 구독
        self.mission_state_publisher = self.create_lifecycle_publisher(String, '/mission_state', self.qos_profile) #미션 상태 발행
        self.direction_publisher = self.create_lifecycle_publisher(String, '/direction', self.qos_profile)   #추적할 라인 방향 발행
        self.line_motor_subscriber = self.create_subscription(String, '/line_motor_state', self.check_line, self.qos_profile)     #라인트레이싱 상태 구독
        self.gui_timer = self.create_timer(0.03, self.gui_callback)

        self.cv_bridge = CvBridge()
        self.canvas = None
        self.panel = None
        self.miss = 0
        self.votes.clear()

        self.get_logger().info('Configuring Complete')
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State):    #노드 활성화단계 전환
        self.get_logger().info('Activating...')
        self.votes.clear()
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
        self.destroy_timer(self.gui_timer)
        self.destroy_subscription(self.CompressedImage)
        self.destroy_publisher(self.direction_publisher)
        self.destroy_publisher(self.mission_state_publisher)
        
        self.get_logger().info('CleanUp Complete')
        return super().on_cleanup(state)

    def on_shutdown(self, state: State):    #노드 종료단계 전환
        self.get_logger().info('Shutdowning...')
        self.activate = False
        self.destroy_publisher(self.line_motor_publisher)
        self.destroy_publisher(self.mission_state_publisher)
        cv2.destroyAllWindows()
        cv2.waitKey(1)

        self.get_logger().info('Shutdowning Complete')
        return super().on_shutdown(state)



    def img_callback(self, img):
        if self.activate == True and self.line == 'play':
            try:
                frame = self.cv_bridge.compressed_imgmsg_to_cv2(img, "bgr8")
                # canvas = frame.copy()
                rect, mask = detect_sign(frame)    # 표지판 감지

                if rect is None:
                    self.votes.clear()
                    self.miss += 1
                    if self.sent and self.miss >= MISS_N:               # 일정 프레임 연속으로 안 보이면 초기화
                        self.get_logger().info('Sign disappeared -> reset')
                        self.sent, self.last_dir = False, None
                    panel = np.zeros((SIZE, SIZE, 3), np.uint8)
                else:
                    self.miss = 0
                    res, panel = by_centroid(crop_sign(frame, rect))    # 좌/우 구별
                    if res:
                        self.votes.append(res)
                    final = Counter(self.votes).most_common(1)[0][0] if self.votes else None
                    x, y, w, h = rect
                    # cv2.rectangle(canvas, (x, y), (x + w, y + h), GREEN, 2)
                    # cv2.rectangle(canvas, (x, y + h // 2), (x + w, y + h), YELLOW, 1)

                    # 최근 VOTE_N프레임 중 VOTE_OK번 이상 같으면 확정 -> 1회만 발행 (노드는 계속 동작)
                    if final and len(self.votes) == VOTE_N and Counter(self.votes)[final] >= VOTE_OK:
                        direction = SIGN_TO_DIRECTION[final]
                        if (not self.sent) or direction != self.last_dir:   # 처음이거나 방향이 바뀌었을 때만 발행
                            self.get_logger().info(f'Sign: {final} -> /direction: {direction}')
                            self.direction_publisher.publish(String(data=direction))
                            self.sent, self.last_dir = True, direction
                            self.sent_text = f'SENT: {direction}'
                            self.sign_detected=True
                if self.sign_detected:
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                    red = cv2.inRange(hsv, R_MIN, R_MAX)
                    redred = tr.extract_contours(red,10000)
                    if redred is not None and self.red_detected==False:
                        self.red_detected = True
                        self.direction_publisher.publish(String(data='both'))
                        self.get_logger().info(f'Exit InterSection: Mola -> /direction: both')
                    if self.red_detected == True and redred is None:
                        self.mission_state_publisher.publish(String(data="interSection"))

                # self.canvas = mask
                self.panel = cv2.resize(panel, (VIEW, VIEW), interpolation=cv2.INTER_NEAREST)

            except Exception as e:
                self.get_logger().error(str(e))

    def gui_callback(self):
        if not self.activate:
            return
        # if self.canvas is not None:
        #     cv2.imshow('camera', self.canvas)       # 카메라 + 판정
        if self.panel is not None:
            cv2.imshow('centroid', self.panel)      # 판단 근거

        key = cv2.waitKey(1)
        if key == ord('q'):
            self.get_logger().info('Keyboard Interrupt (SIGINT)')
            rclpy.shutdown()

    def check_line(self, msg):
        self.line = msg.data
        self.get_logger().info(f'/line_motor_state: {msg.data}')


def main(args=None):
    rclpy.init(args=args)
    node = interSection()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard Interrupt (SIGINT)')
    except Exception as e:
        node.get_logger().error(str(e))
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        node.destroy_node()

if __name__ == "__main__":
    main()

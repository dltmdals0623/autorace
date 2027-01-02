import rclpy                                                        #type: ignore
from rclpy.qos import QoSProfile                                #type: ignore
from rclpy.qos import ReliabilityPolicy                         #type: ignore
from rclpy.lifecycle import LifecycleNode                           #type: ignore
from rclpy.lifecycle import State, TransitionCallbackReturn         #type: ignore
from sensor_msgs.msg import CompressedImage                         #type: ignore
from cv_bridge import CvBridge, CvBridgeError                       #type: ignore
import numpy as np
import cv2

WINDOW = "blended"


class ColorPicker(LifecycleNode):   #라이프사이클 노드 정의
    def __init__(self):             #노드 초기화
        super().__init__('colorPicker')
        self.get_logger().info('Lifecycle node created.')
        self.activate = False
        self.hsv = None                     # 최신 프레임의 HSV
        self.dst = None                     # 최신 프레임 (블러 적용)
        self.hsv_val = np.zeros(6, dtype=int)
        self.cnt = 0

    def on_configure(self, state: State):   #노드 세팅단계 전환
        self.get_logger().info('Configuring...')
        self.qos_profile = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT) #통신 버퍼 크기 10
        self.cv_bridge = CvBridge()

        self.CompressedImage = self.create_subscription(CompressedImage, '/csi_camera_1/compressed', self.img_callback, self.qos_profile)    #카메라 이미지 구독
        self.gui_timer = self.create_timer(0.03, self.gui_callback)    #GUI 갱신 타이머 (spin 안에서 imshow/waitKey 처리)

        self.get_logger().info('Configuring Complete')
        return TransitionCallbackReturn.SUCCESS         #상태 전환 성공 반환

    def on_activate(self, state: State):    #노드 활성화단계 전환
        self.get_logger().info('Activating...')
        self.activate = True
        self.reset_val()
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self.mouse_event)

        self.get_logger().info('Activating Complete')
        return super().on_activate(state)

    def on_deactivate(self, state: State):  #노드 비활성화단계 전환
        self.get_logger().info('Deactivating...')
        self.activate = False
        cv2.destroyAllWindows()

        self.get_logger().info('Deactivating Complete')
        return super().on_deactivate(state)

    def on_cleanup(self, state: State):     #노드 초기화단계 전환
        self.get_logger().info('CleanUp...')
        self.destroy_timer(self.gui_timer)
        self.destroy_subscription(self.CompressedImage)
        self.hsv = None
        self.dst = None

        self.get_logger().info('CleanUp Complete')
        return super().on_cleanup(state)

    def on_shutdown(self, state: State):    #노드 종료단계 전환
        self.get_logger().info('Shutdowning...')
        self.activate = False
        cv2.destroyAllWindows()

        self.get_logger().info('Shutdowning Complete')
        return super().on_shutdown(state)

    # ------------------------------------------------------------------
    def img_callback(self, img):
        if not self.activate:
            return
        try:
            src = self.cv_bridge.compressed_imgmsg_to_cv2(img, "bgr8")
            self.dst = cv2.GaussianBlur(src, (0, 0), 5)
            self.hsv = cv2.cvtColor(self.dst, cv2.COLOR_BGR2HSV)
        except CvBridgeError as e:  #type:ignore
            self.get_logger().error(str(e))

    def gui_callback(self):
        if not self.activate or self.dst is None:
            return

        dst, hsv = self.dst, self.hsv
        mask = cv2.inRange(hsv, self.hsv_val[:3], self.hsv_val[3:])
        mask2 = np.zeros_like(dst)
        mask2[mask > 0] = [127, 255, 255]
        blended = cv2.addWeighted(dst, 1.0, mask2, 1, 0)
        cv2.imshow(WINDOW, blended)

        key = cv2.waitKey(1)
        if key == -1:
            return
        key &= 0xFF

        if key == ord('r'):
            self.reset_val()
        elif key in (ord('l'), ord('o')):   # 저장 대신 현재 값을 로그로 출력
            self.get_logger().info(f'MIN {self.hsv_val[:3].tolist()} MAX {self.hsv_val[3:].tolist()}')
        elif key == ord('q'):
            self.get_logger().info('Quit requested (q)')
            self.trigger_deactivate()

    def mouse_event(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.hsv is None:
            return
        px = self.hsv[y, x].astype(int)

        if self.cnt == 0:
            self.hsv_val = np.append(px, px)
        else:
            self.hsv_val = np.append(np.minimum(self.hsv_val[:3], px),
                                     np.maximum(self.hsv_val[3:], px))
        self.cnt += 1
        self.get_logger().info(f"{px} MIN {self.hsv_val[:3]} MAX {self.hsv_val[3:]}")

    def reset_val(self):
        self.cnt = 0
        self.hsv_val = np.zeros(6, dtype=int)

    def trigger_deactivate(self):
        # 'q' 입력 시 노드 종료 요청 (rclpy.spin 탈출)
        self.activate = False
        cv2.destroyAllWindows()
        rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = ColorPicker()
    # 단독 실행 시 자동으로 configure -> activate
    # (ros2 lifecycle set 으로 직접 전환하려면 아래 두 줄을 지우세요)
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
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

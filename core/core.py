import rclpy                                                    #type: ignore
from rclpy.node import Node                                     #type: ignore
from rclpy.qos import QoSProfile                                #type: ignore
from std_msgs.msg import String                                 #type: ignore
from lifecycle_msgs.msg import Transition                       #type: ignore
from lifecycle_msgs.srv import ChangeState, GetState            #type: ignore

NODE_NAMES = {
    'traffic': 'trafficLight',
    'line':    'lineTracing',
    'sign':    'interSection',
}

class MissionCore(Node):
    def __init__(self):
        super().__init__('missionCore')
        self.change_clients = {}
        self.state_clients = {}
        for key, name in NODE_NAMES.items():
            self.change_clients[key] = self.create_client(ChangeState, f'/{name}/change_state')
            self.state_clients[key] = self.create_client(GetState, f'/{name}/get_state')

        qos = QoSProfile(depth=1)
        self.create_subscription(String, '/line_motor_state', self.on_line_state, qos)
        self.create_subscription(String, '/direction', self.on_direction, qos)
        self.sign_started = False

    def wait_all(self, timeout=30.0):
        for key, name in NODE_NAMES.items():
            ok = self.change_clients[key].wait_for_service(timeout_sec=timeout) and self.state_clients[key].wait_for_service(timeout_sec=timeout)
            if not ok:
                self.get_logger().error(f'{name} 의 lifecycle 서비스를 찾지 못했습니다.')
                return False
        return True

    def get_state(self, key):
        future = self.state_clients[key].call_async(GetState.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=3.0)
        return future.result().current_state.label if future.done() and future.result() else None

    def change_state(self, key, transition_id):
        req = ChangeState.Request()
        req.transition.id = transition_id
        future = self.change_clients[key].call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        return future.done() and future.result() is not None and future.result().success

    def ensure(self, key, target):
        label = self.get_state(key)
        self.get_logger().info(f'[{NODE_NAMES[key]}] 현재 상태: {label}')
        if label is None:
            return False
        if label == 'unconfigured':
            if not self.change_state(key, Transition.TRANSITION_CONFIGURE):
                self.get_logger().error(f'[{NODE_NAMES[key]}] configure 실패')
                return False
            label = 'inactive'
        if target == 'active' and label == 'inactive':
            if not self.change_state(key, Transition.TRANSITION_ACTIVATE):
                self.get_logger().error(f'[{NODE_NAMES[key]}] activate 실패')
                return False
        return True

    def activate_async(self, key):
        req = ChangeState.Request()
        req.transition.id = Transition.TRANSITION_ACTIVATE
        future = self.change_clients[key].call_async(req)

        def done(f):
            ok = f.result() is not None and f.result().success
            self.get_logger().info(f'[{NODE_NAMES[key]}] activate {"성공" if ok else "실패"}')
        future.add_done_callback(done)

    def startup(self):
        for key in ('line', 'sign', 'traffic'):
            if not self.ensure(key, 'inactive'):
                return False
        for key in ('line', 'sign', 'traffic'):
            if not self.ensure(key, 'active'):
                return False
        self.get_logger().info('시작 완료: traffic 이 초록불을 기다리는 중')
        return True

    def on_line_state(self, msg):
        if msg.data == 'play' and not self.sign_started:
            self.sign_started = True
            self.get_logger().info("'play' 수신 -> sign activate")
            self.activate_async('sign')

    def on_direction(self, msg):
        self.get_logger().info(f'/direction 수신: {msg.data}')


def main(args=None):
    rclpy.init(args=args)
    node = MissionCore()
    try:
        if not node.wait_all():
            return
        if not node.startup():
            node.get_logger().error('시작 시퀀스 실패')
            return
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        node.get_logger().error(str(e))
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

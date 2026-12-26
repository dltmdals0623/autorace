import rclpy                                                    #type: ignore
from rclpy.node import Node                                     #type: ignore
from rclpy.qos import QoSProfile                                #type: ignore
from std_msgs.msg import String                                 #type: ignore
from lifecycle_msgs.msg import Transition                       #type: ignore
from lifecycle_msgs.srv import ChangeState, GetState            #type: ignore

NODE_NAMES = {
    'trafficLight': 'traffic',
    'lineTracing': 'line',
    'interSection': 'intersection',
    'levelCrossing': 'level_crossing',
}

BASE_MISSION = 'lineTracing'
MISSION_SEQUENCE = ['trafficLight', 'interSection', 'levelCrossing']


class Core(Node):
    def __init__(self):
        super().__init__('core')
        self.qos_profile = QoSProfile(depth=1)

        self.cm_clients = {
            m: self.create_client(ChangeState, f'/{m}/change_state')
            for m in NODE_NAMES
        }

        self.queue = []
        self.busy = False
        self.index = 0

        self.create_subscription(String, '/mission_state', self.on_mission_state, self.qos_profile)

        self.enqueue([(m, Transition.TRANSITION_CONFIGURE) for m in NODE_NAMES])
        self.get_logger().info('Nodes Configured')
        self.enqueue([(MISSION_SEQUENCE[0], Transition.TRANSITION_ACTIVATE)])
        self.enqueue([(BASE_MISSION, Transition.TRANSITION_ACTIVATE)])
        self.get_logger().info('Traffic/Line Activated')

    def enqueue(self, steps):
        self.queue.extend(steps)
        if not self.busy:
            self.busy = True
            self.run_next()

    def run_next(self):
        if not self.queue:
            self.busy = False
            return
        mission, transition_id = self.queue.pop(0)
        cm_client = self.cm_clients[mission]
        if not cm_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().error(f'{mission} service unavailable')
            self.run_next()
            return
        request = ChangeState.Request()
        request.transition.id = transition_id
        future = cm_client.call_async(request)
        future.add_done_callback(lambda f, m=mission: self.on_response(f, m))

    def on_response(self, future, mission):
        result = future.result()
        if result is None or not result.success:
            self.get_logger().error(f'{mission} transition failed')
        self.run_next()

    def on_mission_state(self, msg):
        mission = msg.data
        if mission not in MISSION_SEQUENCE or MISSION_SEQUENCE.index(mission) != self.index:
            return

        steps = [(mission, Transition.TRANSITION_DEACTIVATE)]

        self.index += 1
        if self.index < len(MISSION_SEQUENCE):
            steps.append((MISSION_SEQUENCE[self.index], Transition.TRANSITION_ACTIVATE))
        self.enqueue(steps)


def main(args=None):
    rclpy.init(args=args)
    node = Core()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
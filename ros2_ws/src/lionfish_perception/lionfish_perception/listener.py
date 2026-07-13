import rclpy
from rclpy.node import Node
from lionfish_interfaces.msg import Detection

class MinimalSubscriber(Node):

    def __init__(self):
        super().__init__('minimal_subscriber')
        self.subscriber = self.create_subscription(Detection, 'detection', self.subscription_callback, 10)

    def subscription_callback(self, msg):
        self.get_logger().info(f'I heard: "{msg.class_name} ({msg.confidence:.2f}) at ({msg.x:.0f}, {msg.y:.0f})"')


def main(args=None):
    rclpy.init(args = args)
    minimal_subscriber = MinimalSubscriber()
    rclpy.spin(minimal_subscriber)
    minimal_subscriber.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
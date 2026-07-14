import rclpy
from rclpy.node import Node
from lionfish_interfaces.msg import Detection
import cv2
from ultralytics import YOLO

class MinimalPublisher(Node):
    
    def __init__(self):
        super().__init__('minimal_publisher')
        self.publisher_ = self.create_publisher(Detection, 'detection', 10)
        self.model = YOLO('models/best.pt')
        self.cap = cv2.VideoCapture('test_videos/test_video.mp4')
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        timer_period = 1.0 / fps
        self.timer = self.create_timer(timer_period, self.timer_callback)

    def timer_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().info('End of video reached')
            return
        results = self.model(frame, verbose=False)

        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = box.conf[0].item()
            class_id = int(box.cls[0].item())
            class_name = self.model.names[class_id]

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 4)
            label = f"{class_name} {confidence:.2f}"
            label_y = int(y1) - 10 if y1 - 10 > 10 else int(y1) + 20
            cv2.putText(frame, label, (int(x1), label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            msg = Detection(
                class_name=class_name,
                confidence=confidence,
                x=(x1+x2)/2,
                y=(y1+y2)/2,
                width=x2-x1,
                height=y2-y1
            )

            self.publisher_.publish(msg)
            self.get_logger().info(f'Publishing: {msg.class_name} ({msg.confidence:.2f}) at ({msg.x:.0f}, {msg.y:.0f})')

        cv2.imshow('Detections', frame)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    minimal_publisher = MinimalPublisher()
    rclpy.spin(minimal_publisher)
    minimal_publisher.destroy_node()
    rclpy.shutdown()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()


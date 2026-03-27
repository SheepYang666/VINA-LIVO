#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np

class LineDetectorNode(Node):
    def __init__(self):
        super().__init__('line_detector_node')

        # 参数
        self.declare_parameter('video_path', '')
        self.declare_parameter('use_gpu', True)
        self.declare_parameter('canny_low', 50)
        self.declare_parameter('canny_high', 150)
        self.declare_parameter('hough_threshold', 80)
        self.declare_parameter('min_line_length', 50)
        self.declare_parameter('max_line_gap', 10)

        video_path = self.get_parameter('video_path').value
        self.use_gpu = self.get_parameter('use_gpu').value

        # 检查GPU
        try:
            if self.use_gpu and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.get_logger().info(f'GPU加速已启用: {cv2.cuda.getCudaEnabledDeviceCount()} 设备')
                self.gpu_available = True
            else:
                self.get_logger().warn('GPU不可用,使用CPU')
                self.gpu_available = False
                self.use_gpu = False
        except:
            self.get_logger().warn('OpenCV未编译CUDA支持,使用CPU')
            self.gpu_available = False
            self.use_gpu = False

        # 发布器
        self.pub_rgb = self.create_publisher(Image, 'lines/rgb', 10)
        self.pub_r = self.create_publisher(Image, 'lines/r', 10)
        self.pub_g = self.create_publisher(Image, 'lines/g', 10)
        self.pub_b = self.create_publisher(Image, 'lines/b', 10)
        self.pub_i = self.create_publisher(Image, 'lines/intensity', 10)

        self.bridge = CvBridge()
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            self.get_logger().error(f'无法打开视频: {video_path}')
            return

        # 读取第一帧获取尺寸
        ret, frame = self.cap.read()
        if ret:
            self.height, self.width = frame.shape[:2]
            self.get_logger().info(f'视频尺寸: {self.width}x{self.height}')
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.timer = self.create_timer(0.033, self.process_frame)  # ~30fps

    def detect_lines(self, gray_img):
        """检测直线并绘制"""
        if self.use_gpu:
            gpu_img = cv2.cuda_GpuMat()
            gpu_img.upload(gray_img)
            gpu_blur = cv2.cuda.createGaussianFilter(cv2.CV_8UC1, cv2.CV_8UC1, (5,5), 1.5)
            gpu_blurred = gpu_blur.apply(gpu_img)
            blurred = gpu_blurred.download()
        else:
            blurred = cv2.GaussianBlur(gray_img, (5,5), 1.5)

        edges = cv2.Canny(blurred,
                         self.get_parameter('canny_low').value,
                         self.get_parameter('canny_high').value)

        lines = cv2.HoughLinesP(edges, 1, np.pi/180,
                               self.get_parameter('hough_threshold').value,
                               minLineLength=self.get_parameter('min_line_length').value,
                               maxLineGap=self.get_parameter('max_line_gap').value)

        return lines

    def draw_lines(self, img, lines, is_gray=False):
        """在图像上绘制直线"""
        if is_gray:
            result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            result = img.copy()

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(result, (x1,y1), (x2,y2), (0,255,0), 2)

        return result

    def process_frame(self):
        """处理视频帧"""
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().info('视频结束')
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            return

        # 分离通道
        b, g, r = cv2.split(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 每个通道独立检测
        lines_rgb = self.detect_lines(gray)
        lines_r = self.detect_lines(r)
        lines_g = self.detect_lines(g)
        lines_b = self.detect_lines(b)
        lines_i = self.detect_lines(gray)

        # 绘制并发布
        self.pub_rgb.publish(self.bridge.cv2_to_imgmsg(self.draw_lines(frame, lines_rgb), 'bgr8'))
        self.pub_r.publish(self.bridge.cv2_to_imgmsg(self.draw_lines(r, lines_r, True), 'bgr8'))
        self.pub_g.publish(self.bridge.cv2_to_imgmsg(self.draw_lines(g, lines_g, True), 'bgr8'))
        self.pub_b.publish(self.bridge.cv2_to_imgmsg(self.draw_lines(b, lines_b, True), 'bgr8'))
        self.pub_i.publish(self.bridge.cv2_to_imgmsg(self.draw_lines(gray, lines_i, True), 'bgr8'))

    def __del__(self):
        if hasattr(self, 'cap'):
            self.cap.release()


def main(args=None):
    rclpy.init(args=args)
    node = LineDetectorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

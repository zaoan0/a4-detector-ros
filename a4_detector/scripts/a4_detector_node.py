#!/usr/bin/env python3
"""ROS 1 camera preview with black-bordered A4 sheet detections."""
from pathlib import Path

import rospy
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image
from ultralytics import YOLO


def main():
    rospy.init_node("a4_detector")
    path = Path(rospy.get_param("~weights")).expanduser()
    if not path.is_file():
        raise FileNotFoundError(path)
    model = YOLO(str(path))
    bridge = CvBridge()
    publisher = rospy.Publisher("~preview", Image, queue_size=1)

    def image_callback(msg):
        try:
            frame = bridge.imgmsg_to_cv2(msg, "bgr8")
            result = model(frame, verbose=False)[0]
            image = bridge.cv2_to_imgmsg(result.plot(), encoding="bgr8")
            image.header = msg.header
            publisher.publish(image)
        except (CvBridgeError, ValueError, RuntimeError) as error:
            rospy.logwarn_throttle(5, str(error))

    topic = rospy.get_param("~image", "/camera/rgb/image_raw")
    rospy.Subscriber(topic, Image, image_callback, queue_size=1, buff_size=2**24)
    rospy.spin()


if __name__ == "__main__":
    main()

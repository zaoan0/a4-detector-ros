# 黑边 A4 纸检测与 ROS 图像预览

> **开发记录**　两组训练日志的文件日期均为 2025 年 9 月 9 日，ONNX 导出脚本为 9 月 10 日，原 ROS 入口为 9 月 27 日。2026 年 12 月 15 日提取指标并重写图像预览入口。

这是从本地训练记录、模型导出工具和 ROS 工作区拆出的视觉实验。公开版重写了 ROS 入口，保留相机图像转换和 YOLO 推理，输出带检测框的预览图。未包含平台控制、硬件驱动、原始图片或模型权重。

## 两次训练的验证记录

metrics 中每个 JSON 提取自一份本地 results.csv，含 100 轮验证数据。下表使用最后一行。原始训练集与验证集的独立性未复核，数值不能作为外部测试结果，也无法确认板端使用的权重版本。

| 本地实验 | Precision | Recall | mAP50 | mAP50–95 |
| --- | --- | --- | --- | --- |
| a4_yolov8n | 0.9986 | 1.0000 | 0.9950 | 0.9830 |
| a4_yolov8m | 0.9889 | 1.0000 | 0.9950 | 0.9501 |

## 用法

1. 在支持 Python 3 的 ROS 1 环境中准备 cv_bridge、rospy、sensor_msgs 和 requirements.txt 中的依赖。把 a4_detector 目录复制到 catkin 工作区的 src 下，构建工作区并加载环境。
2. 通过 rosrun a4_detector a4_detector_node.py _weights:=/path/to/your_a4.pt 启动。使用自己信任的本地权重。默认输入 /camera/rgb/image_raw，输出私有话题 ~preview。用 _image 参数修改输入。
3. tools/compare_models.py 从本地加载 yolo8best.pt 和 yolo8bestm.pt，用摄像头 0 比较结果。tools/export_to_onnx.py --help 展示 ONNX 导出参数。

发布前检查了 Python 语法、ROS 包描述和指标条数。未重新训练或在 ROS 设备上实测。

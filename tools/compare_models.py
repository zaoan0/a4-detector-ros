"""
黑边 A4 纸双模型实时识别对比
同时运行两个 YOLO 模型并排显示识别结果
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time

# 加载两个模型
print("正在加载模型...")
model1 = YOLO("yolo8best.pt")
model2 = YOLO("yolo8bestm.pt")
print("模型加载完成!")

# 模型名称
MODEL_NAMES = ["YOLOv8-best", "YOLOv8-best-m"]

# 颜色配置 - 不同模型用不同颜色
COLORS = [
    (0, 200, 255),  # 橙色 - YOLOv8-best
    (255, 100, 100)  # 蓝色 - YOLOv8-best-m
]

def draw_results(frame, results, model_idx):
    """在帧上绘制检测结果"""
    color = COLORS[model_idx]
    annotated = frame.copy()

    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                # 获取边界框
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                # 获取置信度和类别
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = f"{result.names[cls]} {conf:.2f}"

                # 绘制边界框
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                # 绘制标签背景
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated, (x1, y1 - 25), (x1 + w, y1), color, -1)
                # 绘制标签文字
                cv2.putText(annotated, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return annotated

def add_title(frame, title, fps=None):
    """在帧上添加标题"""
    h, w = frame.shape[:2]
    # 绘制标题背景
    cv2.rectangle(frame, (0, 0), (w, 35), (50, 50, 50), -1)
    # 绘制标题文字
    cv2.putText(frame, title, (10, 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    # 绘制FPS
    if fps is not None:
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (w - 120, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame

def main():
    # 打开USB摄像头（通常索引为1，内置摄像头为0）
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("错误: 无法打开摄像头!")
        return

    # 设置摄像头分辨率
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("按 'q' 退出，按 's' 保存截图")

    # FPS计算
    fps_list = [0, 0]

    while True:
        ret, frame = cap.read()
        if not ret:
            print("错误: 无法读取帧!")
            break

        # 两个模型分别推理
        t1 = time.time()
        results1 = model1(frame, verbose=False)
        t2 = time.time()
        results2 = model2(frame, verbose=False)
        t3 = time.time()

        # 计算FPS
        fps_list[0] = 1.0 / (t2 - t1) if (t2 - t1) > 0 else 0
        fps_list[1] = 1.0 / (t3 - t2) if (t3 - t2) > 0 else 0

        # 绘制结果
        frame1 = draw_results(frame, results1, 0)
        frame2 = draw_results(frame, results2, 1)

        # 添加标题和FPS
        frame1 = add_title(frame1, MODEL_NAMES[0], fps_list[0])
        frame2 = add_title(frame2, MODEL_NAMES[1], fps_list[1])

        # 水平拼接两个结果
        combined = np.hstack([frame1, frame2])

        # 显示
        cv2.imshow("YOLO Models Comparison (Press 'q' to quit)", combined)

        # 按键处理
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"comparison_{int(time.time())}.jpg"
            cv2.imwrite(filename, combined)
            print(f"截图已保存: {filename}")

    # 释放资源
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

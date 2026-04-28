# -*- coding: utf-8 -*-
"""
快速测试脚本 - 测试骨架行为识别模型
"""

import sys
import os
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.skeleton_recognizer import SkeletonActionRecognizer, KeypointsExtractor


def test_skeleton_recognizer():
    """测试骨架行为识别器"""
    print("="*60)
    print("测试骨架行为识别器")
    print("="*60)

    # 创建识别器
    recognizer = SkeletonActionRecognizer(
        model_path="models/weights/agcn-joint.pth",
        device="cpu"  # 使用CPU测试
    )

    # 生成随机关键点序列进行测试
    num_frames = 30
    keypoints_sequence = []

    for i in range(num_frames):
        # 生成17个COCO关键点的模拟数据 (x, y, conf)
        keypoints = np.random.rand(17, 3) * 100
        keypoints[:, 2] = np.random.uniform(0.5, 1.0)  # 置信度
        keypoints_sequence.append(keypoints)

    # 进行行为识别
    print("\n1. 测试基本行为识别:")
    results = recognizer.recognize(keypoints_sequence, top_k=5)
    for action, confidence in results:
        print(f"  {action}: {confidence:.4f}")

    # 测试可疑行为检测
    print("\n2. 测试可疑行为检测:")
    suspicious = recognizer.detect_suspicious_behavior(keypoints_sequence)
    for behavior, score in suspicious.items():
        print(f"  {behavior}: {score:.4f}")

    # 测试关键点格式转换
    print("\n3. 测试关键点格式转换:")
    coco_kp = np.random.rand(17, 3) * 100
    ntu_kp = KeypointsExtractor.to_ntu_format(coco_kp)
    print(f"  COCO格式: {coco_kp.shape} -> NTU格式: {ntu_kp.shape}")

    print("\n" + "="*60)
    print("测试完成!")
    print("="*60)


if __name__ == "__main__":
    test_skeleton_recognizer()

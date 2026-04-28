# -*- coding: utf-8 -*-
"""
集成测试：验证骨架行为识别完整链路
测试 BehaviorAnalyzer + Pose模型 + Skeleton识别器 的整合
"""

import os
import sys
import numpy as np

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 强制使用CPU避免CUDA问题
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def test_behavior_analyzer_with_skeleton():
    """测试 BehaviorAnalyzer 集成骨架识别"""
    print("="*60)
    print("1. 测试 BehaviorAnalyzer 初始化（含骨架识别）")
    print("="*60)

    from src.core import BehaviorAnalyzer

    # 使用 CPU + 启用骨架识别
    analyzer = BehaviorAnalyzer(
        model_path="models/yolov8n.pt",
        pose_model_path="models/yolov8n-pose.pt",
        use_skeleton_recognition=True,
        skeleton_model_path="models/weights/agcn-joint.pth",
        skeleton_device="cpu",
        skeleton_alert_threshold=0.5,
        device="cpu",
        conf_threshold=0.3,
        sequence_length=20,
    )

    print(f"  ✓ 目标检测模型: {'已加载' if analyzer.model else '未加载'}")
    print(f"  ✓ 姿态估计模型: {'已加载' if analyzer.pose_model else '未加载'}")
    print(f"  ✓ 骨架识别器: {'已加载' if analyzer.skeleton_recognizer else '未加载'}")
    print(f"  ✓ 轨迹序列长度: {analyzer.sequence_length}")

    return analyzer


def test_pose_detection(analyzer):
    """测试姿态估计"""
    print("\n" + "="*60)
    print("2. 测试姿态估计（生成随机测试图像）")
    print("="*60)

    # 创建随机测试图像
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    # 检测姿态
    pose_results = analyzer.detect_person_pose(test_image)
    print(f"  检测到 {len(pose_results)} 个人")

    if pose_results:
        for i, det in enumerate(pose_results):
            print(f"  - 人员 {i+1}: bbox={det['bbox']}, keypoints={'有' if det.get('keypoints') is not None else '无'}")

    return pose_results


def test_frame_analysis(analyzer):
    """测试完整帧分析"""
    print("\n" + "="*60)
    print("3. 测试完整帧分析（含骨架识别）")
    print("="*60)

    # 模拟连续帧，累积轨迹
    import time

    for frame_idx in range(15):
        # 每帧生成随机图像 + 随机移动的"人"
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # 模拟检测（由于是随机图，这里只验证不报错）
        results = analyzer.analyze_frame(test_image, frame_time=time.time())

        if frame_idx % 5 == 0:
            print(f"  帧 {frame_idx+1}: 检测到 {len(results.get('detections', []))} 人, "
                  f"报警 {len(results.get('alerts', []))} 个")

    print("  ✓ 帧分析流程完成，无报错")


def test_skeleton_recognizer_direct():
    """直接测试骨架识别器"""
    print("\n" + "="*60)
    print("4. 直接测试骨架识别器")
    print("="*60)

    from src.core.skeleton_recognizer import SkeletonActionRecognizer

    recognizer = SkeletonActionRecognizer(
        model_path="models/weights/agcn-joint.pth",
        device="cpu"
    )

    # 生成随机关键点序列（模拟17个关键点）
    num_frames = 20
    keypoints_sequence = []

    for i in range(num_frames):
        # 17个关键点 x 3坐标(x,y,conf)
        keypoints = np.random.rand(17, 3) * 100
        keypoints[:, 2] = np.random.uniform(0.5, 1.0)
        keypoints_sequence.append(keypoints)

    # 行为识别
    results = recognizer.recognize(keypoints_sequence, top_k=3)
    print("  识别结果 (Top 3):")
    for action, confidence in results:
        print(f"    - {action}: {confidence:.4f}")

    # 可疑行为检测
    suspicious = recognizer.detect_suspicious_behavior(keypoints_sequence)
    print("  可疑行为:")
    for beh, score in suspicious.items():
        if score > 0.1:
            print(f"    - {beh}: {score:.4f}")

    print("  ✓ 骨架识别器测试完成")


def test_config_loading():
    """测试从配置文件加载"""
    print("\n" + "="*60)
    print("5. 测试配置文件读取")
    print("="*60)

    import yaml

    config_path = "config.yaml"
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        behavior = config.get('behavior', {})
        print(f"  use_skeleton_recognition: {behavior.get('use_skeleton_recognition')}")
        print(f"  pose_model_path: {behavior.get('pose_model_path')}")
        print(f"  skeleton_model_path: {behavior.get('skeleton_model_path')}")
        print(f"  skeleton_device: {behavior.get('skeleton_device')}")
        print(f"  skeleton_alert_threshold: {behavior.get('skeleton_alert_threshold')}")
    else:
        print(f"  配置文件不存在: {config_path}")


def main():
    """主测试流程"""
    print("\n" + "="*60)
    print("骨架行为识别集成测试")
    print("="*60 + "\n")

    try:
        # 1. 测试配置读取
        test_config_loading()

        # 2. 测试 BehaviorAnalyzer 初始化
        analyzer = test_behavior_analyzer_with_skeleton()

        # 3. 测试姿态检测
        test_pose_detection(analyzer)

        # 4. 测试完整帧分析
        test_frame_analysis(analyzer)

        # 5. 直接测试骨架识别器
        test_skeleton_recognizer_direct()

        print("\n" + "="*60)
        print("✅ 所有测试通过！")
        print("="*60)
        print("\n使用说明：")
        print("  1. 在 config.yaml 中设置 use_skeleton_recognition: true")
        print("  2. 确保已下载模型:")
        print("     - models/yolov8n-pose.pt (姿态估计)")
        print("     - models/weights/agcn-joint.pt (骨架识别)")
        print("  3. 启动主程序: python main.py")

    except Exception as e:
        print("\n" + "="*60)
        print(f"❌ 测试失败: {e}")
        print("="*60)
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

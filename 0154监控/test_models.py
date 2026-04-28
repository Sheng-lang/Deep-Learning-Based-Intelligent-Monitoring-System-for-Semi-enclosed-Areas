# -*- coding: utf-8 -*-
"""
快速测试脚本 - 验证模型是否正常工作
"""

import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_yolov8():
    """测试YOLOv8目标检测"""
    print("="*50)
    print("测试1: YOLOv8 目标检测")
    print("="*50)
    
    try:
        from ultralytics import YOLO
        
        # 加载模型
        model = YOLO('models/yolov8n.pt')
        print("✓ YOLOv8 模型加载成功")
        
        # 创建一个测试图像 (纯色图像)
        import numpy as np
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # 运行推理
        results = model(test_image, verbose=False)
        print(f"✓ 推理成功，检测到 {len(results[0].boxes)} 个对象")
        
        return True
    except Exception as e:
        print(f"✗ YOLOv8 测试失败: {e}")
        return False


def test_face_recognition():
    """测试人脸识别"""
    print("\n" + "="*50)
    print("测试2: 人脸识别")
    print("="*50)
    
    try:
        from src.core.face_recognizer import FaceRecognizer
        
        # 创建人脸识别器 (使用CPU)
        recognizer = FaceRecognizer(device='cpu')
        print("✓ 人脸识别器创建成功")
        
        # 创建测试图像
        import numpy as np
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # 检测人脸
        results = recognizer.detect_face(test_image)
        print(f"✓ 人脸检测完成: 检测到 {len(results)} 张人脸")
        
        return True
    except Exception as e:
        print(f"✗ 人脸识别测试失败: {e}")
        return False


def test_video_processor():
    """测试视频处理器"""
    print("\n" + "="*50)
    print("测试3: 视频处理器")
    print("="*50)
    
    try:
        from src.core.video_processor import VideoProcessor
        
        # 创建视频处理器
        processor = VideoProcessor()
        print("✓ 视频处理器创建成功")
        
        # 释放资源
        processor.release_all()
        
        return True
    except Exception as e:
        print(f"✗ 视频处理器测试失败: {e}")
        return False


def test_alert_manager():
    """测试报警管理器"""
    print("\n" + "="*50)
    print("测试4: 报警管理器")
    print("="*50)
    
    try:
        from src.core.alert_manager import AlertManager
        
        # 创建报警管理器
        alert_manager = AlertManager()
        print("✓ 报警管理器创建成功")
        
        # 添加测试报警
        alert_id = alert_manager.add_alert(
            alert_type='intrusion',
            zone_id='test_zone',
            camera_id='test_camera',
            confidence=0.95
        )
        print(f"✓ 测试报警添加成功: {alert_id}")
        
        # 停止
        alert_manager.stop()
        
        return True
    except Exception as e:
        print(f"✗ 报警管理器测试失败: {e}")
        return False


def main():
    print("\n" + "="*60)
    print("        智能监控系统 - 模型测试")
    print("="*60)
    
    results = {}
    
    # 运行测试
    results['YOLOv8'] = test_yolov8()
    results['人脸识别'] = test_face_recognition()
    results['视频处理'] = test_video_processor()
    results['报警管理'] = test_alert_manager()
    
    # 汇总结果
    print("\n" + "="*60)
    print("        测试结果汇总")
    print("="*60)
    
    passed = 0
    failed = 0
    
    for name, result in results.items():
        status = "✓ 通过" if result else "✗ 失败"
        print(f"  {name}: {status}")
        if result:
            passed += 1
        else:
            failed += 1
    
    print("-"*60)
    print(f"  通过: {passed}/{len(results)}")
    print(f"  失败: {failed}/{len(results)}")
    print("="*60)
    
    if failed == 0:
        print("\n🎉 所有测试通过！系统可以正常运行。")
    else:
        print(f"\n⚠️  有 {failed} 项测试失败，请检查错误信息。")


if __name__ == '__main__':
    main()

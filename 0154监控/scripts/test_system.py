# -*- coding: utf-8 -*-
"""
测试工具 - 无需摄像头测试系统功能
使用本地图片/视频进行测试
"""

import os
import sys
import cv2
import argparse
import time
import logging
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core import FaceRecognizer, BehaviorAnalyzer
from src.core.video_processor import VideoProcessor
from src.utils.alert import AlertManager
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_face_recognition(image_path: str, face_db_path: str = "data/face_db"):
    """测试人脸识别功能"""
    print("\n" + "="*60)
    print("测试: 人脸识别")
    print("="*60)
    
    # 加载图片
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Cannot load image: {image_path}")
        return
    
    print(f"Image loaded: {image.shape}")
    
    # 初始化人脸识别器
    recognizer = FaceRecognizer(
        detection_threshold=0.7,
        recognition_threshold=0.6,
        device="cpu",
        face_db_path=face_db_path
    )
    
    print(f"\nRegistered faces: {len(recognizer.face_db)}")
    
    # 检测人脸
    faces = recognizer.detect_face(image)
    print(f"\nDetected faces: {len(faces)}")
    
    for i, face in enumerate(faces):
        bbox = face.get('bbox')
        score = face.get('score', 0)
        print(f"  Face {i+1}: bbox={bbox}, score={score:.2f}")
        
        # 提取人脸图片
        if bbox and len(bbox) >= 4:
            x1, y1, x2, y2 = map(int, bbox)
            face_img = image[y1:y2, x1:x2]
            
            # 尝试识别
            matches = recognizer.verify(face_img, top_k=3)
            
            if matches:
                print(f"  Recognition results:")
                for m in matches:
                    print(f"    - {m['name']}: similarity={m['similarity']:.2f}")
            else:
                print(f"  Unknown face (not in database)")
    
    # 保存带框的图片
    output_path = "data/snapshots/test_face_result.jpg"
    os.makedirs("data/snapshots", exist_ok=True)
    
    for face in faces:
        bbox = face.get('bbox')
        if bbox and len(bbox) >= 4:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    cv2.imwrite(output_path, image)
    print(f"\nResult saved to: {output_path}")


def test_behavior_recognition(video_path: str = None):
    """测试行为识别功能"""
    print("\n" + "="*60)
    print("测试: 行为识别")
    print("="*60)
    
    # 初始化行为分析器
    analyzer = BehaviorAnalyzer(
        model_path="models/lstm_behavior.pth",
        device="cpu"
    )
    
    if video_path and os.path.exists(video_path):
        # 使用视频测试
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        
        print(f"Processing video: {video_path}")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            if frame_count > 30:  # 只处理前30帧
                break
            
            results = analyzer.analyze_frame(frame)
            
            if results:
                print(f"\nFrame {frame_count}:")
                for r in results:
                    print(f"  - {r.get('type')}: confidence={r.get('confidence', 0):.2f}")
        
        cap.release()
        print(f"\nProcessed {frame_count} frames")
    else:
        # 创建模拟测试图片
        print("Creating simulated test frame...")
        
        # 创建一个模拟有人行为的图片
        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        test_frame[:] = (200, 200, 200)  # 灰色背景
        
        # 模拟人
        cv2.ellipse(test_frame, (320, 300), (60, 100), 0, 0, 360, (100, 150, 200), -1)
        
        results = analyzer.analyze_frame(test_frame)
        print(f"Analysis result: {results}")


def test_permission_check(face_db_path: str = "data/face_db"):
    """测试权限检查功能"""
    print("\n" + "="*60)
    print("测试: 权限检查")
    print("="*60)
    
    # 初始化人脸识别器
    recognizer = FaceRecognizer(
        detection_threshold=0.7,
        recognition_threshold=0.6,
        device="cpu",
        face_db_path=face_db_path
    )
    
    print(f"Registered faces: {len(recognizer.face_db)}")
    
    # 测试权限检查
    test_cases = [
        ("admin_001", "restricted_zone_1"),
        ("admin_001", "restricted_zone_2"),
        ("manager_001", "restricted_zone_1"),
        ("manager_001", "restricted_zone_2"),
        ("staff_001", "restricted_zone_1"),
        ("visitor_001", "entrance"),
    ]
    
    print("\nPermission check results:")
    for person_id, area_id in test_cases:
        result = recognizer.check_permission(person_id, area_id)
        status = "ALLOWED" if result['allowed'] else "DENIED"
        print(f"  {person_id} -> {area_id}: {status} ({result['reason']})")


def create_test_data():
    """创建测试数据"""
    print("\n" + "="*60)
    print("创建测试数据")
    print("="*60)
    
    os.makedirs("data/face_db", exist_ok=True)
    os.makedirs("data/snapshots", exist_ok=True)
    
    # 创建一个简单的测试人脸图片（模拟）
    # 实际使用时应该用真实人脸照片
    test_face = np.zeros((200, 200, 3), dtype=np.uint8)
    test_face[:] = (180, 150, 130)  # 肤色模拟
    
    # 保存测试图片
    cv2.imwrite("data/snapshots/test_face.jpg", test_face)
    print("Created test image: data/snapshots/test_face.jpg")
    print("\n注意: 请用真实人脸照片替换此测试图片进行实际测试")
    print("可以将手机拍摄的照片复制到项目中使用")


def demo():
    """演示模式 - 不需要实际输入"""
    print("\n" + "="*60)
    print("智能监控系统演示")
    print("="*60)
    
    print("""
系统功能演示:
    
1. 人脸识别: 
   - 自动检测图片中的人脸
   - 与授权人脸库比对
   - 识别人员身份

2. 权限检查:
   - visitor (访客) - 0级
   - staff (员工) - 1级
   - manager (经理) - 2级
   - admin (管理员) - 3级

3. 敏感区域:
   - 研发中心: 需要经理(2级)以上权限
   - 财务室: 需要管理员(3级)权限

4. 报警功能:
   - 未授权闯入报警
   - 可疑行为预警(摔倒/斗殴/奔跑)

测试步骤:
1. 先录入人脸: 访问 http://127.0.0.1:8080 -> 人脸录入
2. 上传人脸照片，设置权限级别
3. 在"实时监控"页面查看分析结果
""")


def main():
    parser = argparse.ArgumentParser(description="智能监控系统测试工具")
    parser.add_argument('command', nargs='?', choices=['face', 'behavior', 'permission', 'demo', 'init'],
                       help='测试命令')
    parser.add_argument('-i', '--image', help='测试图片路径')
    parser.add_argument('-v', '--video', help='测试视频路径')
    
    args = parser.parse_args()
    
    if args.command == 'face' or args.command is None:
        if args.image:
            test_face_recognition(args.image)
        else:
            print("Usage: python test_system.py face -i <image_path>")
            print("\n示例:")
            print("  python test_system.py face -i data/snapshots/test_face.jpg")
    
    elif args.command == 'behavior':
        test_behavior_recognition(args.video)
    
    elif args.command == 'permission':
        test_permission_check()
    
    elif args.command == 'demo':
        demo()
    
    elif args.command == 'init':
        create_test_data()


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
创建更真实的人脸测试图片
"""

import cv2
import numpy as np
import os

os.makedirs("data/test_media", exist_ok=True)

def create_realistic_face(name="user", output_path="data/test_media/user_face.jpg"):
    """创建更真实的人脸测试图"""
    # 创建更大的图片
    width, height = 400, 500
    img = np.ones((height, width, 3), dtype=np.uint8) * 220
    
    # 浅灰色背景
    img[:] = (210, 210, 210)
    
    # 蓝色顶部背景（类似证件照）
    img[0:80] = (180, 190, 220)
    
    # 人脸 - 椭圆
    face_center = (200, 240)
    face_axes = (90, 120)
    cv2.ellipse(img, face_center, face_axes, 0, 0, 360, (195, 165, 145), -1)
    
    # 头发
    cv2.ellipse(img, (200, 160), (85, 50), 0, 0, 180, (60, 40, 30), -1)
    
    # 眼睛区域
    left_eye = (165, 220)
    right_eye = (235, 220)
    
    # 眼白
    cv2.ellipse(img, left_eye, (22, 15), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, right_eye, (22, 15), 0, 0, 360, (255, 255, 255), -1)
    
    # 虹膜/瞳孔
    cv2.circle(img, left_eye, 10, (80, 60, 40), -1)
    cv2.circle(img, right_eye, 10, (80, 60, 40), -1)
    
    # 眼睛高光
    cv2.circle(img, (170, 217), 3, (255, 255, 255), -1)
    cv2.circle(img, (240, 217), 3, (255, 255, 255), -1)
    
    # 眉毛
    cv2.ellipse(img, (165, 190), (25, 8), 0, 0, 180, (50, 35, 25), 3)
    cv2.ellipse(img, (235, 190), (25, 8), 0, 0, 180, (50, 35, 25), 3)
    
    # 鼻子
    nose_bridge = [(200, 235), (200, 270)]
    for i, pt in enumerate(nose_bridge):
        cv2.circle(img, pt, 3 - i, (170, 140, 120), -1)
    
    # 鼻翼
    cv2.circle(img, (185, 275), 8, (175, 145, 125), 2)
    cv2.circle(img, (215, 275), 8, (175, 145, 125), 2)
    
    # 嘴巴
    mouth_center = (200, 310)
    cv2.ellipse(img, mouth_center, (30, 12), 0, 0, 180, (180, 100, 90), 2)
    
    # 嘴唇
    cv2.ellipse(img, (200, 305), (25, 8), 0, 0, 180, (200, 120, 110), -1)
    cv2.ellipse(img, (200, 315), (25, 8), 0, 180, 360, (220, 150, 140), -1)
    
    # 耳朵
    cv2.ellipse(img, (105, 240), (15, 30), 0, 0, 360, (195, 165, 145), -1)
    cv2.ellipse(img, (295, 240), (15, 30), 0, 0, 360, (195, 165, 145), -1)
    
    # 下巴阴影
    cv2.ellipse(img, (200, 350), (60, 30), 0, 0, 180, (180, 150, 130), 2)
    
    # 文字信息
    cv2.putText(img, name.upper(), (100, 420), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)
    cv2.putText(img, "SMART MONITOR TEST", (70, 455), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
    
    cv2.imwrite(output_path, img)
    print(f"Created: {output_path}")

def create_different_faces():
    """创建多个不同的人脸测试图"""
    
    # 经理级别 - 张经理
    create_realistic_face("张经理", "data/test_media/manager_zhang.jpg")
    
    # 管理员 - 李总
    create_realistic_face("李总", "data/test_media/admin_li.jpg")
    
    # 员工 - 王五  
    create_realistic_face("王五", "data/test_media/staff_wang.jpg")
    
    # 访客
    create_realistic_face("访客", "data/test_media/visitor.jpg")

def create_test_with_real_photo():
    """提示用户添加真实照片"""
    print("\n" + "="*60)
    print("提示: 为了更好测试，建议添加真实人脸照片")
    print("="*60)
    print("""
你可以:
1. 用手机自拍一张正面照片
2. 复制到 data/test_media/ 目录
3. 用这个人脸照片进行录入和测试

建议的照片要求:
- 正面免冠照片
- 脸部清晰，光线充足
- 背景简单
- 文件格式: JPG 或 PNG
""")

def main():
    print("Creating realistic test face images...")
    
    create_different_faces()
    create_test_with_real_photo()
    
    print("\n完成!")

if __name__ == "__main__":
    main()

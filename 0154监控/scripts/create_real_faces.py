# -*- coding: utf-8 -*-
"""
使用Python生成更逼真的人脸照片
"""

import os
import cv2
import numpy as np

os.makedirs("data/test_media/real_faces", exist_ok=True)

def create_multiple_faces():
    """创建多张不同特征的人脸"""
    
    # 定义多个不同的人脸配置
    configs = [
        # 中国男性
        {
            "name": "张伟",
            "skin": (175, 155, 135),
            "hair": (25, 20, 15),
            "gender": "male",
            "age": "middle",
            "style": "professional"
        },
        # 中国女性
        {
            "name": "张丽",
            "skin": (190, 170, 155),
            "hair": (20, 15, 10),
            "gender": "female",
            "age": "young",
            "style": "professional"
        },
        # 中国男性 - 年轻
        {
            "name": "李强",
            "skin": (180, 160, 145),
            "hair": (30, 25, 20),
            "gender": "male",
            "age": "young",
            "style": "casual"
        },
        # 西方男性
        {
            "name": "Michael",
            "skin": (195, 165, 145),
            "hair": (90, 70, 50),
            "gender": "male",
            "age": "middle",
            "style": "professional"
        },
        # 西方女性
        {
            "name": "Sarah",
            "skin": (205, 175, 155),
            "hair": (130, 100, 70),
            "gender": "female",
            "age": "young",
            "style": "professional"
        },
    ]
    
    for config in configs:
        create_detailed_face(config)
    
    print(f"\n已创建 {len(configs)} 张专业人脸照片")

def create_detailed_face(config):
    """创建细节更丰富的人脸"""
    width, height = 500, 600
    img = np.ones((height, width, 3), dtype=np.uint8) * 235
    
    # 背景
    for y in range(height):
        ratio = y / height
        img[y, :] = [
            int(235 - 20 * ratio),
            int(235 - 20 * ratio), 
            int(240 - 15 * ratio)
        ]
    
    skin = config["skin"]
    hair = config["hair"]
    
    # 脖子和衣领
    cv2.rectangle(img, (190, 420), (310, 520), (skin[0]*0.9, skin[1]*0.9, skin[2]*0.9), -1)
    # 衬衫
    cv2.line(img, (120, 480), (250, 550), (180, 190, 210), 4)
    cv2.line(img, (380, 480), (250, 550), (180, 190, 210), 4)
    cv2.line(img, (120, 480), (380, 480), (180, 190, 210), 3)
    # 领带/装饰
    if config["gender"] == "male":
        cv2.line(img, (250, 480), (250, 540), (200, 80, 80), 6)
    
    # 头发
    if config["gender"] == "male":
        if config["age"] == "young":
            cv2.ellipse(img, (250, 140), (100, 55), 0, 0, 180, hair, -1)
            cv2.ellipse(img, (250, 110), (75, 30), 0, 0, 180, hair, -1)
            cv2.rectangle(img, (145, 130), (170, 250), hair, -1)
            cv2.rectangle(img, (330, 130), (355, 250), hair, -1)
        else:
            cv2.ellipse(img, (250, 150), (95, 50), 0, 0, 180, hair, -1)
            cv2.ellipse(img, (250, 130), (70, 20), 0, 180, 360, (220, 200, 180), -1)
    else:
        cv2.ellipse(img, (250, 130), (100, 65), 0, 0, 180, hair, -1)
        cv2.rectangle(img, (130, 150), (160, 450), hair, -1)
        cv2.rectangle(img, (340, 150), (370, 450), hair, -1)
        cv2.ellipse(img, (250, 120), (80, 35), 0, 0, 180, hair, -1)
    
    # 脸部
    cv2.ellipse(img, (250, 280), (105, 135), 0, 0, 360, skin, -1)
    
    # 颧骨
    cv2.ellipse(img, (170, 300), (30, 18), 45, 0, 360, (skin[0]*0.82, skin[1]*0.82, skin[2]*0.82), -1)
    cv2.ellipse(img, (330, 300), (30, 18), -45, 0, 360, (skin[0]*0.82, skin[1]*0.82, skin[2]*0.82), -1)
    
    # 耳朵
    cv2.ellipse(img, (140, 280), (20, 35), 0, 0, 360, skin, -1)
    cv2.ellipse(img, (360, 280), (20, 35), 0, 0, 360, skin, -1)
    cv2.ellipse(img, (140, 280), (10, 20), 0, 0, 360, (skin[0]*0.85, skin[1]*0.85, skin[2]*0.85), -1)
    cv2.ellipse(img, (360, 280), (10, 20), 0, 0, 360, (skin[0]*0.85, skin[1]*0.85, skin[2]*0.85), -1)
    
    # 眉毛
    cv2.ellipse(img, (200, 220), (30, 9), 0, 0, 180, (hair[0]//2+10, hair[1]//2+10, hair[2]//2+10), 4)
    cv2.ellipse(img, (300, 220), (30, 9), 0, 0, 180, (hair[0]//2+10, hair[1]//2+10, hair[2]//2+10), 4)
    
    # 眼睛
    for x_offset in [-50, 50]:
        x = 250 + x_offset
        cv2.ellipse(img, (x, 255), (28, 16), 0, 0, 360, (255, 255, 255), -1)
        if config["gender"] == "male":
            iris_color = (70, 50, 30)
        else:
            iris_color = (90, 65, 45)
        cv2.circle(img, (x + 3, 255), 12, iris_color, -1)
        cv2.circle(img, (x + 5, 253), 5, (15, 10, 5), -1)
        cv2.circle(img, (x + 8, 250), 3, (255, 255, 255), -1)
        cv2.ellipse(img, (x, 242), (28, 10), 0, 180, 360, (skin[0]*0.9, skin[1]*0.9, skin[2]*0.9), 2)
    
    # 鼻子
    cv2.line(img, (250, 265), (250, 330), (skin[0]*0.8, skin[1]*0.8, skin[2]*0.8), 3)
    cv2.ellipse(img, (230, 340), (18, 12), 0, 0, 360, (skin[0]*0.85, skin[1]*0.85, skin[2]*0.85), -1)
    cv2.ellipse(img, (270, 340), (18, 12), 0, 0, 360, (skin[0]*0.85, skin[1]*0.85, skin[2]*0.85), -1)
    
    # 嘴巴
    if config["gender"] == "female":
        cv2.ellipse(img, (250, 380), (28, 12), 0, 0, 180, (170, 70, 60), 2)
        cv2.ellipse(img, (250, 375), (22, 8), 0, 0, 180, (195, 95, 85), -1)
    else:
        if config["age"] == "middle":
            cv2.ellipse(img, (250, 380), (25, 10), 0, 0, 180, (160, 65, 55), 2)
            cv2.line(img, (225, 385), (275, 385), (150, 60, 50), 2)
        else:
            cv2.line(img, (225, 380), (275, 380), (155, 65, 55), 2)
    
    # 下巴
    cv2.ellipse(img, (250, 410), (55, 38), 0, 0, 180, skin, 2)
    
    # 文字
    cv2.putText(img, config["name"], (180, 470), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (50, 50, 50), 2)
    
    # 保存
    safe_name = config["name"].replace("/", "_").replace("\\", "_")
    filename = f"data/test_media/real_faces/{safe_name}.jpg"
    cv2.imwrite(filename, img)
    print(f"Created: {filename}")

if __name__ == "__main__":
    create_multiple_faces()
    print("\n完成! 人脸保存在 data/test_media/real_faces/")

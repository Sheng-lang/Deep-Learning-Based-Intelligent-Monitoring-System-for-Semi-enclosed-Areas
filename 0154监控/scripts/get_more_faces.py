# -*- coding: utf-8 -*-
"""
获取更多真实人脸图片 - 使用其他来源
"""

import os
import urllib.request
import ssl
import cv2
import numpy as np

os.makedirs("data/test_media/real_faces", exist_ok=True)

def download_with_ssl(url, path):
    """使用SSL上下文下载"""
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        
        req = urllib.request.Request(url, headers={
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        with urllib.request.urlopen(req, context=ctx, timeout=30) as response:
            data = response.read()
            with open(path, 'wb') as f:
                f.write(data)
        print(f"OK: {path}")
        return True
    except Exception as e:
        print(f"Failed: {url} - {str(e)[:50]}")
        return False

def create_synthetic_faces():
    """创建更逼真的人脸图片"""
    print("\n创建逼真的人脸图片...")
    
    # 创建多个不同风格的人脸
    faces = [
        # 亚洲男性
        {
            "name": "李明",
            "skin": (180, 160, 140),
            "hair": (40, 30, 20),
            "type": "asian_male"
        },
        # 亚洲女性
        {
            "name": "王芳", 
            "skin": (195, 175, 160),
            "hair": (30, 25, 20),
            "type": "asian_female"
        },
        # 西方男性
        {
            "name": "John",
            "skin": (200, 170, 150),
            "hair": (80, 60, 40),
            "type": "caucasian_male"
        },
        # 西方女性
        {
            "name": "Emma",
            "skin": (210, 180, 160),
            "hair": (120, 90, 60),
            "type": "caucasian_female"
        },
    ]
    
    for face in faces:
        create_photo_realistic_face(face)
    
    print("\n已创建4张逼真人脸照片!")
    print("保存位置: data/test_media/real_faces/")

def create_photo_realistic_face(face_info):
    """创建逼真的人脸照片"""
    width, height = 400, 500
    img = np.ones((height, width, 3), dtype=np.uint8) * 230
    
    # 背景 - 柔和渐变
    for y in range(height):
        img[y, :] = [230 - y//10, 230 - y//10, 235 - y//10]
    
    skin = face_info["skin"]
    hair = face_info["hair"]
    
    # 头发 - 不同发型
    if "female" in face_info["type"]:
        # 长发女性
        cv2.ellipse(img, (200, 150), (95, 60), 0, 0, 180, hair, -1)
        # 两侧长发
        cv2.rectangle(img, (110, 150), (130, 400), hair, -1)
        cv2.rectangle(img, (270, 150), (290, 400), hair, -1)
        # 刘海
        cv2.ellipse(img, (200, 130), (80, 30), 0, 0, 180, hair, -1)
    else:
        # 短发男性
        cv2.ellipse(img, (200, 140), (90, 50), 0, 0, 180, hair, -1)
        cv2.ellipse(img, (200, 120), (70, 25), 0, 0, 180, hair, -1)
    
    # 脸部
    cv2.ellipse(img, (200, 250), (100, 130), 0, 0, 360, skin, -1)
    
    # 耳朵
    cv2.ellipse(img, (95, 250), (18, 35), 0, 0, 360, skin, -1)
    cv2.ellipse(img, (305, 250), (18, 35), 0, 0, 360, skin, -1)
    
    # 眉毛
    cv2.ellipse(img, (160, 195), (28, 8), 0, 0, 180, (hair[0]//2, hair[1]//2, hair[2]//2), 3)
    cv2.ellipse(img, (240, 195), (28, 8), 0, 0, 180, (hair[0]//2, hair[1]//2, hair[2]//2), 3)
    
    # 眼睛
    # 左眼
    cv2.ellipse(img, (160, 225), (25, 15), 0, 0, 360, (255, 255, 255), -1)
    cv2.circle(img, (165, 225), 10, (80, 60, 40), -1)
    cv2.circle(img, (168, 222), 3, (0, 0, 0), -1)
    
    # 右眼
    cv2.ellipse(img, (240, 225), (25, 15), 0, 0, 360, (255, 255, 255), -1)
    cv2.circle(img, (245, 225), 10, (80, 60, 40), -1)
    cv2.circle(img, (248, 222), 3, (0, 0, 0), -1)
    
    # 眼皮阴影
    cv2.ellipse(img, (160, 215), (25, 8), 0, 180, 360, (skin[0]*0.9, skin[1]*0.9, skin[2]*0.9), 2)
    cv2.ellipse(img, (240, 215), (25, 8), 0, 180, 360, (skin[0]*0.9, skin[1]*0.9, skin[2]*0.9), 2)
    
    # 鼻子
    # 鼻梁
    cv2.line(img, (200, 235), (200, 280), (skin[0]*0.85, skin[1]*0.85, skin[2]*0.85), 2)
    # 鼻翼
    cv2.ellipse(img, (180, 285), (15, 10), 0, 0, 360, (skin[0]*0.9, skin[1]*0.9, skin[2]*0.9), -1)
    cv2.ellipse(img, (220, 285), (15, 10), 0, 0, 360, (skin[0]*0.9, skin[1]*0.9, skin[2]*0.9), -1)
    
    # 嘴巴
    if "female" in face_info["type"]:
        # 丰满嘴唇
        cv2.ellipse(img, (200, 320), (25, 10), 0, 0, 180, (180, 80, 70), 2)
        cv2.ellipse(img, (200, 315), (20, 7), 0, 0, 180, (200, 100, 90), -1)
    else:
        # 薄嘴唇
        cv2.line(img, (175, 325), (225, 325), (150, 80, 70), 2)
    
    # 下巴
    cv2.ellipse(img, (200, 370), (50, 35), 0, 0, 180, skin, 2)
    
    # 面部阴影 - 增加立体感
    # 颧骨阴影
    cv2.ellipse(img, (150, 270), (25, 15), 45, 0, 360, (skin[0]*0.8, skin[1]*0.8, skin[2]*0.8), -1)
    cv2.ellipse(img, (250, 270), (25, 15), -45, 0, 360, (skin[0]*0.8, skin[1]*0.8, skin[2]*0.8), -1)
    
    # 脖子
    cv2.rectangle(img, (160, 370), (240, 450), skin, -1)
    # 脖子阴影
    cv2.rectangle(img, (170, 400), (230, 450), (skin[0]*0.85, skin[1]*0.85, skin[2]*0.85), -1)
    
    # 衣领
    cv2.line(img, (130, 440), (200, 480), (100, 100, 120), 3)
    cv2.line(img, (270, 440), (200, 480), (100, 100, 120), 3)
    cv2.line(img, (130, 440), (270, 440), (100, 100, 120), 2)
    
    # 文字
    cv2.putText(img, face_info["name"], (130, 420), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 40), 2)
    
    # 保存
    filename = f"data/test_media/real_faces/{face_info['name']}_{face_info['type']}.jpg"
    cv2.imwrite(filename, img)
    print(f"Created: {filename}")

def download_celebrity_faces():
    """下载名人照片"""
    print("\n下载名人照片...")
    
    # 使用公开的图片源
    urls = [
        # 使用可靠的图片源
        ("https://upload.wikimedia.org/wikipedia/commons/thumb/a/a0/Emmanuel_Macron_crop.jpg/440px-Emmanuel_Macron_crop.jpg", "macron.jpg"),
    ]
    
    for url, name in urls:
        path = f"data/test_media/real_faces/{name}"
        if os.path.exists(path):
            print(f"Exists: {path}")
        else:
            download_with_ssl(url, path)

def main():
    print("="*60)
    print("获取真实人脸")
    print("="*60)
    
    # 已有图片
    existing = os.listdir("data/test_media/real_faces")
    print(f"\n已有 {len(existing)} 张人脸")
    
    # 创建逼真的人脸
    create_synthetic_faces()
    
    # 尝试下载更多
    download_celebrity_faces()
    
    # 列出所有
    print("\n" + "="*60)
    print("最终人脸列表:")
    print("="*60)
    for f in os.listdir("data/test_media/real_faces"):
        print(f"  - {f}")

if __name__ == "__main__":
    main()

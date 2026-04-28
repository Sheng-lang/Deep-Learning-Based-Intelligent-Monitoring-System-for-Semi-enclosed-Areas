# -*- coding: utf-8 -*-
"""
下载测试素材 - 人脸图片和测试视频
"""

import os
import urllib.request
import zipfile

# 创建目录
os.makedirs("data/test_media", exist_ok=True)

# 公开测试图片URL (LFW人脸数据库的部分图片 - 已授权用于测试)
TEST_FACE_URLS = [
    # 一些公开的测试人脸图片
    ("https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg", "lena.jpg"),
    ("https://raw.githubusercontent.com/opencv/opencv/master/samples/data/messi5.jpg", "messi.jpg"),
    ("https://raw.githubusercontent.com/opencv/opencv/master/samples/data/fruits.jpg", "fruits.jpg"),
]

def download_file(url, path):
    """下载文件"""
    try:
        print(f"Downloading: {url}")
        urllib.request.urlretrieve(url, path)
        print(f"Saved to: {path}")
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False

def create_sample_video():
    """创建简单的测试视频"""
    import cv2
    import numpy as np
    
    print("\nCreating sample video...")
    
    # 创建视频写入器
    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('data/test_media/sample_video.mp4', fourcc, 10.0, (width, height))
    
    # 生成30帧的简单视频
    for i in range(30):
        # 创建彩色背景
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = (50 + i*5, 100, 150)  # 渐变背景
        
        # 画一个简单的圆形（模拟人）
        center = (320 + i*2, 240)
        cv2.circle(frame, center, 80, (200, 150, 100), -1)
        
        # 添加文字
        cv2.putText(frame, f'Frame {i+1}', (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        out.write(frame)
    
    out.release()
    print("Created: data/test_media/sample_video.mp4")

def create_face_collage():
    """创建人脸测试拼图"""
    import cv2
    import numpy as np
    
    print("\nCreating face test image...")
    
    # 创建一个简单的测试图像（模拟多个人脸）
    width, height = 800, 400
    img = np.ones((height, width, 3), dtype=np.uint8) * 200
    
    # 画几个圆形模拟人脸位置
    positions = [(150, 200), (400, 200), (650, 200)]
    
    for i, (x, y) in enumerate(positions):
        # 脸部
        cv2.circle(img, (x, y), 60, (220, 180, 160), -1)
        # 眼睛
        cv2.circle(img, (x-20, y-15), 10, (50, 50, 50), -1)
        cv2.circle(img, (x+20, y-15), 10, (50, 50, 50), -1)
        # 嘴巴
        cv2.ellipse(img, (x, y+25), (20, 10), 0, 0, 180, (50, 50, 50), 2)
        # 标签
        cv2.putText(img, f'Face {i+1}', (x-40, y+100), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    cv2.imwrite('data/test_media/test_faces.jpg', img)
    print("Created: data/test_media/test_faces.jpg")

def create_id_card_sample():
    """创建证件照风格的测试图"""
    import cv2
    import numpy as np
    
    print("\nCreating ID card style test image...")
    
    width, height = 400, 500
    img = np.ones((height, width, 3), dtype=np.uint8) * 240
    
    # 蓝色背景
    img[0:100] = (180, 180, 200)
    
    # 人脸区域（椭圆）
    cv2.ellipse(img, (200, 220), (100, 130), 0, 0, 360, (220, 180, 160), -1)
    
    # 眼睛
    cv2.circle(img, (165, 200), 12, (50, 50, 50), -1)
    cv2.circle(img, (235, 200), 12, (50, 50, 50), -1)
    
    # 嘴巴
    cv2.ellipse(img, (200, 270), (25, 15), 0, 0, 180, (150, 80, 80), 2)
    
    # 文字
    cv2.putText(img, 'TEST USER', (100, 420), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(img, 'ID: 001', (130, 450), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
    
    cv2.imwrite('data/test_media/test_id_photo.jpg', img)
    print("Created: data/test_media/test_id_photo.jpg")

def create_group_photo():
    """创建多人合照测试图"""
    import cv2
    import numpy as np
    
    print("\nCreating group photo test image...")
    
    width, height = 900, 400
    img = np.ones((height, width, 3), dtype=np.uint8) * 180
    
    # 画5个人
    positions = [(150, 200), (300, 200), (450, 200), (600, 200), (750, 200)]
    colors = [(220, 180, 160), (200, 170, 150), (230, 190, 165), 
              (210, 175, 155), (225, 185, 160)]
    
    for i, ((x, y), color) in enumerate(zip(positions, colors)):
        # 身体
        cv2.rectangle(img, (x-50, y+50), (x+50, y+200), color, -1)
        # 头部
        cv2.circle(img, (x, y), 45, color, -1)
        # 眼睛
        cv2.circle(img, (x-15, y-5), 6, (50, 50, 50), -1)
        cv2.circle(img, (x+15, y-5), 6, (50, 50, 50), -1)
    
    # 添加文字
    cv2.putText(img, 'Group Test Photo - 5 People', (200, 350), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    
    cv2.imwrite('data/test_media/test_group.jpg', img)
    print("Created: data/test_media/test_group.jpg")

def main():
    print("="*50)
    print("智能监控系统 - 测试素材下载")
    print("="*50)
    
    # 下载测试图片
    print("\n[1/4] Downloading sample images...")
    for url, name in TEST_FACE_URLS:
        path = os.path.join("data/test_media", name)
        if os.path.exists(path):
            print(f"  Already exists: {path}")
        else:
            download_file(url, path)
    
    # 创建测试视频
    print("\n[2/4] Creating sample video...")
    if os.path.exists("data/test_media/sample_video.mp4"):
        print("  Already exists: data/test_media/sample_video.mp4")
    else:
        create_sample_video()
    
    # 创建人脸测试图
    print("\n[3/4] Creating face test images...")
    create_face_collage()
    create_id_card_sample()
    create_group_photo()
    
    print("\n" + "="*50)
    print("完成！测试素材已保存到 data/test_media/")
    print("="*50)
    print("""
测试素材列表:
  data/test_media/lena.jpg          - 经典测试人脸
  data/test_media/messi.jpg        - 足球运动员
  data/test_media/fruits.jpg       - 水果图片
  data/test_media/sample_video.mp4 - 测试视频
  data/test_media/test_faces.jpg   - 多人脸测试图
  data/test_media/test_id_photo.jpg - 证件照风格
  data/test_media/test_group.jpg   - 5人合照

使用方法:
1. 先访问 http://127.0.0.1:8080
2. 进入"人脸录入"页面
3. 上传 test_id_photo.jpg 录入人脸
4. 进入"实时监控"页面
5. 用"图片测试"功能上传测试图片
""")

if __name__ == "__main__":
    main()

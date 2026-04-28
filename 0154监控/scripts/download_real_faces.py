# -*- coding: utf-8 -*-
"""
从LFW数据集下载真实人脸图片
"""

import os
import urllib.request
import zipfile
import ssl
import numpy as np

# 创建目录
os.makedirs("data/test_media/real_faces", exist_ok=True)

# LFW数据集下载链接
LFW_URLS = [
    # LFW部分人脸 - 使用scikit-learn缓存的镜像
    ("https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/k.jpg", "person1.jpg"),
]

def download_with_ssl(url, path):
    """使用SSL上下文下载"""
    try:
        # 创建不验证SSL的上下文（仅用于测试）
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, context=ctx, timeout=30) as response:
            data = response.read()
            with open(path, 'wb') as f:
                f.write(data)
        print(f"OK: {path}")
        return True
    except Exception as e:
        print(f"Failed: {url} - {e}")
        return False

def download_from_github():
    """从GitHub下载示例人脸"""
    print("\n尝试从GitHub下载示例人脸...")
    
    # 使用一个已知的公开人脸图片
    urls = [
        # face_recognition库的例子图片
        ("https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/two_people.jpg", "two_people.jpg"),
        ("https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama.jpg", "obama.jpg"),
        ("https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/biden.jpg", "biden.jpg"),
    ]
    
    for url, name in urls:
        path = f"data/test_media/real_faces/{name}"
        if os.path.exists(path):
            print(f"Exists: {path}")
            continue
        download_with_ssl(url, path)

def create_face_from_camera_hint():
    """提示用户用手机拍照"""
    print("""
================================================================
              如何获取真实人脸照片
================================================================

方法1: 用手机自拍
  1. 用手机前置摄像头自拍一张正面照片
  2. 通过微信/QQ/数据线传到电脑
  3. 保存到: data/test_media/real_faces/ 目录

方法2: 拍摄他人照片
  1. 拍摄同事/朋友的照片
  2. 尽量选择光线充足、正面朝向镜头的照片
  3. 保存到: data/test_media/real_faces/ 目录

方法3: 使用现有照片
  - 微信/QQ头像
  - 证件照
  - 任何包含人脸的照片

================================================================
推荐照片要求:
  - 正面免冠照
  - 脸部占据照片主体
  - 光线均匀
  - 背景简单
  - JPG或PNG格式
================================================================
""")

def try_scikit_learn():
    """尝试使用scikit-learn获取LFW数据"""
    try:
        from sklearn.datasets import fetch_lfw_people
        print("\n正在从scikit-learn下载LFW人脸数据集...")
        
        # 下载LFW数据
        lfw_people = fetch_lfw_people(min_faces_per_person=70, resize=0.4)
        
        # 保存一些人脸图片
        images = lfw_people.images
        names = lfw_people.target_names
        targets = lfw_people.target
        
        print(f"下载成功! 共 {len(images)} 张人脸")
        print(f"人物: {names}")
        
        # 保存前20张不同人的图片
        import cv2
        saved = 0
        for i in range(min(20, len(images))):
            # 转换为BGR格式保存
            img = (images[i] * 255).astype(np.uint8)
            img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            person_idx = targets[i]
            name = names[person_idx].replace(' ', '_')
            
            path = f"data/test_media/real_faces/lfw_{name}_{i}.jpg"
            cv2.imwrite(path, img_bgr)
            saved += 1
        
        print(f"已保存 {saved} 张人脸到 data/test_media/real_faces/")
        return True
        
    except Exception as e:
        print(f"无法从scikit-learn下载: {e}")
        return False

def try_pytorch():
    """尝试使用PyTorch获取数据"""
    try:
        import urllib.request
        import zipfile
        
        print("\n尝试下载LFW数据集...")
        
        # LFW官方下载链接
        url = "http://vis-www.cs.umass.edu/lfw/lfw.tgz"
        zip_path = "data/test_media/lfw.tgz"
        
        if os.path.exists(zip_path):
            print("LFW数据已存在")
        else:
            print(f"下载中: {url}")
            # 这个可能比较慢
            
        create_face_from_camera_hint()
        
    except Exception as e:
        print(f"Error: {e}")
        create_face_from_camera_hint()

def main():
    print("="*60)
    print("获取真实人脸测试图片")
    print("="*60)
    
    # 先尝试scikit-learn
    if not try_scikit_learn():
        # 尝试从GitHub下载
        download_from_github()
    
    # 提示用户
    create_face_from_camera_hint()
    
    print("\n完成!")

if __name__ == "__main__":
    main()

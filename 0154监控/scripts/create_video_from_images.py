#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从图片文件夹中随机选取指定数量图片，合成视频
"""

import os
import random
import cv2

# ========== 配置区 ==========
IMAGE_DIR = "/Users/y/Desktop/df-face"       # 图片文件夹路径
OUTPUT_VIDEO = "/Users/y/Desktop/random_20.mp4"  # 输出视频路径
NUM_IMAGES = 20                              # 随机选取图片数量
FPS = 1                                      # 视频帧率（每秒切换几张图）
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}

def create_video_from_images(image_dir, output_path, num_images=20, fps=1):
    # 1. 收集所有图片
    all_images = []
    for root, dirs, files in os.walk(image_dir):
        for f in files:
            ext = os.path.splitext(f.lower())[1]
            if ext in IMG_EXTS:
                all_images.append(os.path.join(root, f))

    if not all_images:
        print(f"❌ 在 {image_dir} 中未找到图片")
        return

    print(f"📁 共找到 {len(all_images)} 张图片")

    # 2. 随机选取
    if len(all_images) <= num_images:
        selected = all_images[:]
        print(f"⚠️  图片数量不足 {num_images} 张，使用全部 {len(selected)} 张")
    else:
        selected = random.sample(all_images, num_images)

    print(f"✅ 随机选取 {len(selected)} 张图片")

    # 3. 读取第一张图片确定尺寸
    first_img = cv2.imread(selected[0])
    if first_img is None:
        print(f"❌ 无法读取图片: {selected[0]}")
        return

    height, width = first_img.shape[:2]
    print(f"📐 视频尺寸: {width} x {height}")

    # 4. 创建视频写入器（用 H.264 编码，浏览器可直接播放）
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    # 如果 avc1 不支持（Linux），回退到 H264
    if not out.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'H264')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # 5. 写入每张图片（每张显示 1/FPS 秒，即 fps=1 时每张停留 1 秒）
    for i, img_path in enumerate(selected):
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️  跳过无法读取的图片: {img_path}")
            continue

        # 统一尺寸
        img = cv2.resize(img, (width, height))
        out.write(img)
        print(f"  [{i+1}/{len(selected)}] {os.path.basename(img_path)}")

    out.release()
    print(f"\n✅ 视频已保存: {output_path}")


if __name__ == '__main__':
    create_video_from_images(IMAGE_DIR, OUTPUT_VIDEO, NUM_IMAGES, FPS)

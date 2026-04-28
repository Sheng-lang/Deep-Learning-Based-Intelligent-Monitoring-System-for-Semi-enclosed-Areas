# -*- coding: utf-8 -*-
"""
数据集处理工具
功能：
1. 数据整理 - 按人员分类
2. 数据增强 - 模拟不同距离、角度、低分辨率
3. 数据划分 - 训练集/验证集/测试集
4. 格式转换 - 支持多种模型训练格式
"""

import os
import sys
import cv2
import numpy as np
import shutil
import json
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import random
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatasetProcessor:
    """数据集处理器"""
    
    def __init__(self, input_dir: str, output_dir: str):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def process_lfw(self) -> Dict:
        """处理 LFW 数据集"""
        lfw_dir = os.path.join(self.input_dir, 'LFW', 'lfw')
        if not os.path.exists(lfw_dir):
            logger.warning(f"LFW 目录不存在: {lfw_dir}")
            return {'status': 'not_found'}
        
        # 检查是目录结构还是直接图片文件
        items = os.listdir(lfw_dir)
        has_subdirs = any(os.path.isdir(os.path.join(lfw_dir, item)) for item in items)
        
        # 统计信息
        stats = {
            'total_images': 0,
            'persons': defaultdict(int),
            'images_per_person': []
        }
        
        if has_subdirs:
            # 目录结构: lfw/Person_Name/image.jpg
            for person in os.listdir(lfw_dir):
                person_dir = os.path.join(lfw_dir, person)
                if not os.path.isdir(person_dir):
                    continue
                    
                images = [f for f in os.listdir(person_dir) 
                         if f.endswith(('.jpg', '.png'))]
                stats['persons'][person] = len(images)
                stats['total_images'] += len(images)
        else:
            # 直接图片文件: lfw/Person_Name_001.jpg
            for filename in items:
                if not filename.endswith('.jpg') and not filename.endswith('.png'):
                    continue
                    
                # 解析文件名获取人员名称
                # 格式: John_Doe_0001.jpg
                name = filename.rsplit('_', 1)[0].replace('_', ' ')
                stats['persons'][name] += 1
                stats['total_images'] += 1
        
        # 保存统计信息
        stats['images_per_person'] = [
            {'person': k, 'count': v} 
            for k, v in sorted(stats['persons'].items(), key=lambda x: x[1], reverse=True)
        ][:20]  # 前20个人
        
        logger.info(f"LFW 处理完成: {stats['total_images']} 张图片, {len(stats['persons'])} 个人物")
        
        return stats
    
    def create_augmented_samples(
        self, 
        image_path: str, 
        output_dir: str,
        augmentations: List[str] = None
    ) -> List[str]:
        """
        创建增强样本 - 模拟不同距离、角度、低分辨率
        
        增强类型:
        - 模糊 (blur): 模拟远距离或运动模糊
        - 缩小 (resize): 模拟远距离
        - 旋转 (rotate): 模拟不同角度
        - 亮度调整 (brightness): 不同光照条件
        - 噪声 (noise): 低质量图像
        """
        if augmentations is None:
            augmentations = ['blur', 'resize', 'rotate', 'brightness', 'noise']
        
        img = cv2.imread(image_path)
        if img is None:
            return []
        
        filename = os.path.basename(image_path)
        name_without_ext = os.path.splitext(filename)[0]
        output_paths = []
        
        h, w = img.shape[:2]
        
        # 1. 模糊 - 模拟远距离或运动模糊
        if 'blur' in augmentations:
            # 高斯模糊
            for ksize in [5, 9, 15]:
                blurred = cv2.GaussianBlur(img, (ksize, ksize), 0)
                out_path = os.path.join(output_dir, f"{name_without_ext}_blur_{ksize}.jpg")
                cv2.imwrite(out_path, blurred)
                output_paths.append(out_path)
        
        # 2. 缩小 - 模拟远距离
        if 'resize' in augmentations:
            for scale in [0.75, 0.5, 0.25]:
                new_h, new_w = int(h * scale), int(w * scale)
                resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
                out_path = os.path.join(output_dir, f"{name_without_ext}_resize_{int(scale*100)}.jpg")
                cv2.imwrite(out_path, resized)
                output_paths.append(out_path)
        
        # 3. 旋转 - 模拟不同角度
        if 'rotate' in augmentations:
            for angle in [-30, -15, 15, 30]:
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
                out_path = os.path.join(output_dir, f"{name_without_ext}_rotate_{angle}.jpg")
                cv2.imwrite(out_path, rotated)
                output_paths.append(out_path)
        
        # 4. 亮度调整
        if 'brightness' in augmentations:
            for alpha in [0.5, 0.75, 1.25, 1.5]:  # 亮度系数
                brightened = np.clip(img * alpha, 0, 255).astype(np.uint8)
                out_path = os.path.join(output_dir, f"{name_without_ext}_bright_{int(alpha*100)}.jpg")
                cv2.imwrite(out_path, brightened)
                output_paths.append(out_path)
        
        # 5. 噪声 - 模拟低质量图像
        if 'noise' in augmentations:
            for noise_level in [15, 25]:
                noise = np.random.randn(*img.shape) * noise_level
                noisy = np.clip(img + noise, 0, 255).astype(np.uint8)
                out_path = os.path.join(output_dir, f"{name_without_ext}_noise_{noise_level}.jpg")
                cv2.imwrite(out_path, noisy)
                output_paths.append(out_path)
        
        return output_paths
    
    def split_dataset(
        self,
        data_dir: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        output_dir: str = None
    ) -> Dict:
        """
        划分训练集/验证集/测试集
        
        Args:
            data_dir: 数据目录 (按人员分类的子目录)
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            output_dir: 输出目录
        """
        if output_dir is None:
            output_dir = self.output_dir
            
        if train_ratio + val_ratio + test_ratio != 1.0:
            raise ValueError("比例之和必须等于 1.0")
        
        # 创建输出目录
        for split in ['train', 'val', 'test']:
            os.makedirs(os.path.join(output_dir, split), exist_ok=True)
        
        stats = {'train': 0, 'val': 0, 'test': 0}
        
        # 获取所有人员目录
        person_dirs = [d for d in os.listdir(data_dir) 
                      if os.path.isdir(os.path.join(data_dir, d))]
        
        for person in person_dirs:
            person_dir = os.path.join(data_dir, person)
            images = [f for f in os.listdir(person_dir) 
                     if f.endswith(('.jpg', '.png', '.jpeg'))]
            
            random.shuffle(images)
            
            n = len(images)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            
            splits = {
                'train': images[:n_train],
                'val': images[n_train:n_train + n_val],
                'test': images[n_train + n_val:]
            }
            
            for split_name, split_images in splits.items():
                split_person_dir = os.path.join(output_dir, split_name, person)
                os.makedirs(split_person_dir, exist_ok=True)
                
                for img in split_images:
                    src = os.path.join(person_dir, img)
                    dst = os.path.join(split_person_dir, img)
                    shutil.copy2(src, dst)
                    stats[split_name] += 1
        
        logger.info(f"数据集划分完成: 训练集 {stats['train']}, 验证集 {stats['val']}, 测试集 {stats['test']}")
        
        return stats
    
    def create_face_database_from_lfw(
        self,
        output_path: str = "data/faces/face_db",
        max_persons: int = 100,
        images_per_person: int = 3
    ) -> int:
        """
        从 LFW 数据集创建人脸特征库
        
        Args:
            output_path: 输出路径
            max_persons: 最大人数
            images_per_person: 每个人使用的图片数量
        """
        lfw_dir = os.path.join(self.input_dir, 'LFW', 'lfw')
        if not os.path.exists(lfw_dir):
            logger.error(f"LFW 目录不存在: {lfw_dir}")
            return 0
        
        # 收集每个人员的图片 - 支持目录结构
        person_images = defaultdict(list)
        
        items = os.listdir(lfw_dir)
        has_subdirs = any(os.path.isdir(os.path.join(lfw_dir, item)) for item in items)
        
        if has_subdirs:
            # 目录结构: lfw/Person_Name/image.jpg
            for person in os.listdir(lfw_dir):
                person_dir = os.path.join(lfw_dir, person)
                if not os.path.isdir(person_dir):
                    continue
                for img_file in os.listdir(person_dir):
                    if img_file.endswith(('.jpg', '.png')):
                        person_images[person].append(os.path.join(person_dir, img_file))
        else:
            # 直接文件: lfw/Person_Name_001.jpg
            for filename in items:
                if not filename.endswith('.jpg'):
                    continue
                name = filename.rsplit('_', 1)[0].replace('_', ' ')
                person_images[name].append(os.path.join(lfw_dir, filename))
        
        # 限制人数
        persons = list(person_images.keys())[:max_persons]
        
        logger.info(f"正在创建人脸特征库: {len(persons)} 人...")
        
        # 创建样本库目录
        output_person_dir = os.path.join(output_path, "samples")
        os.makedirs(output_person_dir, exist_ok=True)
        
        count = 0
        for person in persons:
            person_dir = os.path.join(output_person_dir, person.replace(' ', '_'))
            os.makedirs(person_dir, exist_ok=True)
            
            # 复制图片
            for img_path in person_images[person][:images_per_person]:
                dst = os.path.join(person_dir, os.path.basename(img_path))
                shutil.copy2(img_path, dst)
                count += 1
        
        logger.info(f"人脸样本库创建完成: {count} 张图片")
        
        return count
    
    def generate_dataset_info(self, output_path: str = None) -> Dict:
        """生成数据集信息报告"""
        info = {
            'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'source_dir': self.input_dir,
            'datasets': {}
        }
        
        # 检查各数据集
        datasets = ['LFW', 'FDDB', 'WIDER_FACE', 'UTKFace']
        
        for ds_name in datasets:
            ds_path = os.path.join(self.input_dir, ds_name)
            if os.path.exists(ds_path):
                # 统计
                total_files = 0
                total_dirs = 0
                
                for root, dirs, files in os.walk(ds_path):
                    total_files += len([f for f in files if f.endswith(('.jpg', '.png', '.zip', '.tar'))])
                    total_dirs += len(dirs)
                
                info['datasets'][ds_name] = {
                    'status': 'available',
                    'files': total_files,
                    'subdirs': total_dirs
                }
            else:
                info['datasets'][ds_name] = {'status': 'not_found'}
        
        # 保存报告
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(info, f, f, ensure_ascii=False, indent=2)
        
        return info


def augment_lfw_dataset(
    input_dir: str,
    output_dir: str,
    max_samples: int = 500,
    augmentations: List[str] = None
) -> int:
    """
    增强 LFW 数据集
    
    为每个人创建不同条件的变体:
    - 模糊 (远距离/运动模糊)
    - 缩小 (模拟远距离)
    - 旋转 (不同角度)
    - 亮度变化 (不同光照)
    - 噪声 (低质量)
    """
    processor = DatasetProcessor(input_dir, output_dir)
    lfw_dir = os.path.join(input_dir, 'LFW', 'lfw')
    
    if not os.path.exists(lfw_dir):
        logger.error(f"LFW 目录不存在: {lfw_dir}")
        return 0
    
    # 收集人员 - 直接图片文件格式
    person_images = defaultdict(list)
    
    items = os.listdir(lfw_dir)
    has_subdirs = any(os.path.isdir(os.path.join(lfw_dir, item)) for item in items)
    
    if has_subdirs:
        # 目录结构: lfw/Person_Name/image.jpg
        for person in os.listdir(lfw_dir):
            person_dir = os.path.join(lfw_dir, person)
            if not os.path.isdir(person_dir):
                continue
            for img_file in os.listdir(person_dir):
                if img_file.endswith('.jpg'):
                    person_images[person].append(os.path.join(person_dir, img_file))
    else:
        # 直接文件: lfw/Person_Name_001.jpg
        for filename in items:
            if not filename.endswith('.jpg'):
                continue
            name = filename.rsplit('_', 1)[0].replace('_', ' ')
            person_images[name].append(os.path.join(lfw_dir, filename))
    
    # 限制样本数
    persons = list(person_images.keys())[:max_samples]
    
    aug_dir = os.path.join(output_dir, 'LFW_augmented')
    os.makedirs(aug_dir, exist_ok=True)
    
    total = 0
    for i, person in enumerate(persons):
        if i % 50 == 0:
            logger.info(f"处理进度: {i}/{len(persons)}")
        
        person_dir = os.path.join(aug_dir, person.replace(' ', '_'))
        os.makedirs(person_dir, exist_ok=True)
        
        # 对每个人的图片进行增强
        for img_path in person_images[person][:2]:  # 每个人取2张图
            # 复制原图
            shutil.copy2(img_path, os.path.join(person_dir, os.path.basename(img_path)))
            total += 1
            
            # 生成增强样本
            aug_paths = processor.create_augmented_samples(img_path, person_dir, augmentations)
            total += len(aug_paths)
    
    logger.info(f"数据增强完成: 共 {total} 张图片")
    return total


def main():
    parser = argparse.ArgumentParser(description='数据集处理工具')
    parser.add_argument('-i', '--input', default='data/datasets', help='输入目录')
    parser.add_argument('-o', '--output', default='data/processed', help='输出目录')
    parser.add_argument('-m', '--mode', choices=['info', 'augment', 'split', 'face_db', 'all'],
                       default='info', help='处理模式')
    parser.add_argument('--max-samples', type=int, default=500, help='最大样本数')
    parser.add_argument('--augmentations', nargs='+', 
                       default=['blur', 'resize', 'rotate', 'brightness', 'noise'],
                       help='增强类型')
    
    args = parser.parse_args()
    
    processor = DatasetProcessor(args.input, args.output)
    
    if args.mode == 'info' or args.mode == 'all':
        print("\n" + "="*60)
        print("数据集信息")
        print("="*60)
        info = processor.generate_dataset_info()
        
        print(f"\n生成时间: {info['generated_at']}")
        print(f"源目录: {info['source_dir']}")
        print("\n数据集状态:")
        
        for ds_name, ds_info in info['datasets'].items():
            status = ds_info.get('status', 'unknown')
            if status == 'available':
                print(f"  [OK] {ds_name}: {ds_info.get('files', 0)} 个文件")
            else:
                print(f"  [--] {ds_name}: 未找到")
        
        # LFW 详细信息
        lfw_stats = processor.process_lfw()
        if lfw_stats.get('status') != 'not_found':
            print(f"\nLFW 数据集详情:")
            print(f"  总图片数: {lfw_stats.get('total_images', 0)}")
            print(f"  人物数量: {len(lfw_stats.get('persons', {}))}")
            print("\n  图片最多的人物:")
            for item in lfw_stats.get('images_per_person', [])[:5]:
                print(f"    - {item['person']}: {item['count']} 张")
    
    if args.mode == 'augment' or args.mode == 'all':
        print("\n" + "="*60)
        print("数据增强")
        print("="*60)
        augment_lfw_dataset(
            args.input, 
            args.output, 
            max_samples=args.max_samples,
            augmentations=args.augmentations
        )
    
    if args.mode == 'face_db' or args.mode == 'all':
        print("\n" + "="*60)
        print("创建人脸特征库")
        print("="*60)
        processor.create_face_database_from_lfw(
            output_path=os.path.join(args.output, 'face_db')
        )
    
    if args.mode == 'split':
        print("\n" + "="*60)
        print("数据集划分")
        print("="*60)
        # 使用已处理的数据进行划分
        aug_dir = os.path.join(args.output, 'LFW_augmented')
        if os.path.exists(aug_dir):
            processor.split_dataset(aug_dir)
        else:
            logger.warning("请先运行增强模式 (--mode augment)")
    
    print("\n处理完成!")
    print(f"输出目录: {args.output}")


if __name__ == '__main__':
    main()

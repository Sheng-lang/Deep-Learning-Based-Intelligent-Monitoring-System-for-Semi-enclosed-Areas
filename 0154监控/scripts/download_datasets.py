# -*- coding: utf-8 -*-
"""
数据集下载脚本
收集公开人脸识别和行为识别数据集
"""

import os
import sys
import requests
import zipfile
import tarfile
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DatasetDownloader:
    """数据集下载器 - 支持多个公开人脸数据集"""
    
    # 公开数据集配置 (包含可直接下载的链接)
    DATASETS = {
        'FDDB': {
            'name': 'FDDB',
            'description': 'Face Detection Data Set and Benchmark',
            'urls': [
                'https://github.com/cezs/FDDB/archive/refs/heads/master.zip',
            ],
            'size_approx': '500MB',
            'type': 'zip',
            'git_repo': True
        },
        'LFW': {
            'name': 'LFW',
            'description': 'Labeled Faces in the Wild',
            'urls': [
                'https://ndownloader.figshare.com/files/5976018',
            ],
            'size_approx': '300MB',
            'type': 'tar'
        },
        'WIDER_FACE': {
            'name': 'WIDER_FACE',
            'description': 'WIDER FACE Dataset for face detection',
            'urls': [
                'https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/wider_face_train.zip',
                'https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/wider_face_val.zip',
            ],
            'size_approx': '2GB',
            'type': 'zip'
        },
        'CelebA': {
            'name': 'CelebA',
            'description': 'CelebA Dataset for face attributes',
            'urls': [
                'https://docs.google.com/uc?export=download&id=0B7EVK8r0v71pZjFTYXZWM3FNOEk',
            ],
            'size_approx': '12GB',
            'type': 'zip',
            'requires_google': True
        },
        'Caltech_WebFaces': {
            'name': 'Caltech_WebFaces',
            'description': 'Caltech Web Face Dataset',
            'urls': [
                'http://www.vision.caltech.edu/Image_Datasets/Caltech_10K_WebFaces/Images/10k_webfaces.tgz',
            ],
            'size_approx': '500MB',
            'type': 'tar'
        }
    }
    
    # 需要手动下载的数据集 (需要注册或特殊访问)
    MANUAL_DATASETS = {
        '300-W': {
            'name': '300-W',
            'description': '300 Faces In-the-Wild Challenge - 人脸关键点检测',
            'url': 'https://ibug.doc.ic.ac.uk/resources/300-W/',
            'requires_registration': True,
            'size': '135MB'
        },
        'UTKFace': {
            'name': 'UTKFace',
            'description': 'UTKFace 大规模人脸数据集 (年龄、性别、种族标注)',
            'url': 'https://susanqq.github.io/UTKFace/',
            'requires_registration': True,
            'size': '1.3GB',
            'alt_url': 'https://github.com/aicip/UTKFace'
        },
        'WFLW': {
            'name': 'WFLW',
            'description': 'Wider Facial Landmarks in the Wild',
            'url': 'https://wywu.github.io/projects/LAB/WFLW.html',
            'requires_registration': True,
            'size': '350MB'
        }
    }
    
    def __init__(self, output_dir: str = "data/datasets"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def download_file(self, url: str, dest_path: str, chunk_size: int = 8192) -> bool:
        """下载文件带进度显示"""
        try:
            # 处理 Google Drive
            if 'docs.google.com' in url:
                session = requests.Session()
                response = session.get(url, stream=True, timeout=300)
                
                # 获取实际文件URL
                for key, value in response.cookies.items():
                    if key.startswith('GOOGLE'):
                        token = value
                
                if 'token' in locals():
                    url = f"https://docs.google.com/uc?export=download&confirm=1&id=0B7EVK8r0v71pZjFTYXZWM3FNOEk"
                    response = session.get(url, stream=True, timeout=300)
            else:
                response = requests.get(url, stream=True, timeout=300, headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                })
            
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            
            with open(dest_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            progress = (downloaded / total_size) * 100
                            speed = downloaded / (1024 * 1024)  # MB
                            print(f"\r下载进度: {progress:.1f}% ({speed:.1f} MB)", end='', flush=True)
            
            print()  # 换行
            logger.info(f"下载完成: {dest_path}")
            return True
            
        except Exception as e:
            logger.error(f"下载失败: {e}")
            if os.path.exists(dest_path):
                os.remove(dest_path)
            return False
    
    def extract_archive(self, archive_path: str, extract_dir: str = None) -> bool:
        """解压归档文件"""
        if extract_dir is None:
            extract_dir = os.path.dirname(archive_path)
            
        try:
            logger.info(f"正在解压: {archive_path}")
            
            if archive_path.endswith('.zip'):
                with zipfile.ZipFile(archive_path, 'r') as zf:
                    zf.extractall(extract_dir)
            elif archive_path.endswith('.tar.gz') or archive_path.endswith('.tgz'):
                with tarfile.open(archive_path, 'r:gz') as tf:
                    tf.extractall(extract_dir)
            elif archive_path.endswith('.tar'):
                with tarfile.open(archive_path, 'r') as tf:
                    tf.extractall(extract_dir)
            
            logger.info(f"解压完成: {extract_dir}")
            return True
            
        except Exception as e:
            logger.error(f"解压失败: {e}")
            return False
    
    def download_dataset(self, name: str) -> bool:
        """下载指定数据集"""
        if name not in self.DATASETS:
            logger.error(f"未知数据集: {name}")
            return False
        
        dataset = self.DATASETS[name]
        dataset_dir = os.path.join(self.output_dir, name)
        os.makedirs(dataset_dir, exist_ok=True)
        
        success = False
        for url in dataset.get('urls', []):
            filename = url.split('/')[-1]
            dest_path = os.path.join(dataset_dir, filename)
            
            if os.path.exists(dest_path):
                logger.info(f"文件已存在: {dest_path}")
                success = True
                continue
                
            logger.info(f"正在下载 {name} from {url}")
            if self.download_file(url, dest_path):
                self.extract_archive(dest_path, dataset_dir)
                success = True
        
        return success
    
    def list_available(self) -> None:
        """列出可用数据集"""
        print("\n" + "="*60)
        print("可自动下载的数据集:")
        print("="*60)
        for key, ds in self.DATASETS.items():
            print(f"  {key}")
            print(f"    描述: {ds['description']}")
            print(f"    大小: {ds['size_approx']}")
            print()
        
        print("="*60)
        print("需要手动下载的数据集 (需要注册):")
        print("="*60)
        for key, ds in self.MANUAL_DATASETS.items():
            print(f"  {key}")
            print(f"    描述: {ds['description']}")
            print(f"    大小: {ds['size']}")
            print(f"    网址: {ds['url']}")
            print()


def check_dependencies():
    """检查必要的依赖"""
    required = ['requests', 'PIL', 'numpy', 'cv2']
    missing = []
    
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    
    if missing:
        print(f"缺少依赖包: {', '.join(missing)}")
        print(f"请运行: pip install requests Pillow numpy opencv-python")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description='人脸识别数据集下载工具')
    parser.add_argument('-o', '--output', default='data/datasets', help='输出目录')
    parser.add_argument('-l', '--list', action='store_true', help='列出可用数据集')
    parser.add_argument('-d', '--download', type=str, help='下载指定数据集')
    parser.add_argument('-a', '--all', action='store_true', help='下载所有可用的数据集')
    parser.add_argument('-s', '--status', action='store_true', help='查看已下载的数据集状态')
    args = parser.parse_args()
    
    if not check_dependencies():
        sys.exit(1)
    
    downloader = DatasetDownloader(args.output)
    
    if args.list:
        downloader.list_available()
        
    elif args.download:
        downloader.download_dataset(args.download)
        
    elif args.all:
        print("开始下载所有可用的数据集...")
        for name in ['FDDB', 'LFW', 'WIDER_FACE']:
            print(f"\n{'='*50}")
            print(f"正在下载: {name}")
            print('='*50)
            downloader.download_dataset(name)
            
    elif args.status:
        print("\n" + "="*50)
        print("已下载的数据集状态:")
        print("="*50)
        for name in os.listdir(args.output):
            path = os.path.join(args.output, name)
            if os.path.isdir(path):
                files = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
                print(f"  {name}: {len(files)} 个文件")
        print()
        
    else:
        parser.print_help()
        print("\n示例用法:")
        print("  python download_datasets.py -l                    # 列出可用数据集")
        print("  python download_datasets.py -d FDDB               # 下载 FDDB 数据集")
        print("  python download_datasets.py -a                     # 下载所有可用数据集")
        print("  python download_datasets.py -s                     # 查看已下载状态")


if __name__ == '__main__':
    main()

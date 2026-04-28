# -*- coding: utf-8 -*-
"""
预训练模型下载脚本
自动下载YOLOv8、人脸检测模型等
"""

import os
import sys
import requests
import zipfile
import logging
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


class ModelDownloader:
    """模型下载器"""
    
    # 模型配置
    MODELS = {
        'yolov8n': {
            'name': 'YOLOv8 Nano',
            'url': 'https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt',
            'size': '6.3MB',
            'description': '轻量级目标检测模型，适合实时监控'
        },
        'yolov8n-pose': {
            'name': 'YOLOv8 Nano Pose',
            'url': 'https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n-pose.pt',
            'size': '6.4MB',
            'description': '人体姿态估计模型(17关键点)，用于骨架行为识别'
        },
        'yolov8s': {
            'name': 'YOLOv8 Small',
            'url': 'https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt',
            'size': '22MB',
            'description': '平衡速度和精度'
        },
        'yolov8m': {
            'name': 'YOLOv8 Medium',
            'url': 'https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8m.pt',
            'size': '52MB',
            'description': '较高精度'
        },
        'yolov8n-face': {
            'name': 'YOLOv8 Face',
            'url': 'https://github.com/derinqin/yolov8-face/releases/download/v1.0/yolov8n-face.onnx',
            'size': '17MB',
            'description': '人脸检测模型'
        }
    }

    # 骨架行为识别模型 (基于姿态关键点)
    SKELETON_MODELS = {
        'st-gcn': {
            'name': 'ST-GCN (Kinetics-skeleton)',
            'url': 'https://download.openmmlab.com/mmaction/skeleton/st-gcn/stgcn_80e_ntu60_xsub_keypoint_3d/stgcn_80e_ntu60_xsub_keypoint_3d-ff5e3d4d.pth',
            'size': '约30MB',
            'description': '时空图卷积网络，在NTU-RGB+D数据集上预训练，支持60种行为识别',
            'input_type': 'skeleton (17关键点3D坐标)',
            'num_classes': 60
        },
        'agcn-joint': {
            'name': 'AGCN Joint (NTU60)',
            'url': 'https://download.openmmlab.com/mmaction/skeleton/2s-agcn/2sagcn_80e_ntu60_xsub_keypoint_3d/2sagcn_80e_ntu60_xsub_keypoint_3d-3bed61ba.pth',
            'size': '约70MB',
            'description': '自适应图卷积网络(Joint流)，在NTU60数据集上达到86.06%准确率',
            'input_type': 'skeleton (17关键点3D坐标)',
            'num_classes': 60
        },
        'agcn-bone': {
            'name': 'AGCN Bone (NTU60)',
            'url': 'https://download.openmmlab.com/mmaction/skeleton/2s-agcn/2sagcn_80e_ntu60_xsub_bone_3d/2sagcn_80e_ntu60_xsub_bone_3d-278b8815.pth',
            'size': '约70MB',
            'description': '自适应图卷积网络(Bone流)，在NTU60数据集上达到86.89%准确率',
            'input_type': 'skeleton (骨骼流)',
            'num_classes': 60
        }
    }
    
    def __init__(self, output_dir: str = "models"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'weights'), exist_ok=True)
    
    def download_file(self, url: str, dest_path: str, show_progress: bool = True) -> bool:
        """下载文件"""
        try:
            response = requests.get(url, stream=True, timeout=300)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            chunk_size = 8192
            downloaded = 0
            
            with open(dest_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
            
            if show_progress:
                logger.info(f"✓ 下载完成: {dest_path}")
            return True
            
        except Exception as e:
            logger.error(f"✗ 下载失败: {e}")
            if os.path.exists(dest_path):
                os.remove(dest_path)
            return False
    
    def list_models(self):
        """列出可用模型"""
        logger.info("\n" + "="*60)
        logger.info("【目标检测模型】")
        logger.info("="*60)

        for key, info in self.MODELS.items():
            logger.info(f"\n【{key}】")
            logger.info(f"  名称: {info['name']}")
            logger.info(f"  大小: {info['size']}")
            logger.info(f"  说明: {info['description']}")

        logger.info("\n" + "="*60)
        logger.info("【骨架行为识别模型 (LSTM/GCN)】")
        logger.info("="*60)

        for key, info in self.SKELETON_MODELS.items():
            logger.info(f"\n【{key}】")
            logger.info(f"  名称: {info['name']}")
            logger.info(f"  大小: {info['size']}")
            logger.info(f"  说明: {info['description']}")
            logger.info(f"  输入类型: {info['input_type']}")
            logger.info(f"  类别数: {info['num_classes']}")

        logger.info("\n" + "="*60)
    
    def download_model(self, model_key: str) -> bool:
        """下载指定模型"""
        if model_key not in self.MODELS:
            logger.error(f"未知模型: {model_key}")
            return False
        
        info = self.MODELS[model_key]
        filename = f"{model_key}.pt"
        
        # onnx模型用不同扩展名
        if '.onnx' in info['url']:
            filename = f"{model_key}.onnx"
        
        dest_path = os.path.join(self.output_dir, filename)
        
        if os.path.exists(dest_path):
            logger.info(f"模型已存在: {dest_path}")
            return True
        
        logger.info(f"正在下载 {info['name']}...")
        logger.info(f"URL: {info['url']}")
        
        return self.download_file(info['url'], dest_path)
    
    def download_all(self) -> dict:
        """下载所有模型"""
        results = {}
        for key in self.MODELS.keys():
            logger.info(f"\n[{key}]")
            results[key] = self.download_model(key)

        # 下载骨架模型
        for key in self.SKELETON_MODELS.keys():
            logger.info(f"\n[{key}]")
            results[key] = self.download_skeleton_model(key)
        return results

    def list_skeleton_models(self):
        """列出骨架行为识别模型"""
        logger.info("\n" + "="*60)
        logger.info("【骨架行为识别模型】")
        logger.info("="*60)

        for key, info in self.SKELETON_MODELS.items():
            logger.info(f"\n【{key}】")
            logger.info(f"  名称: {info['name']}")
            logger.info(f"  大小: {info['size']}")
            logger.info(f"  说明: {info['description']}")
            logger.info(f"  输入类型: {info['input_type']}")
            logger.info(f"  类别数: {info['num_classes']}")
            logger.info(f"  URL: {info['url']}")

        logger.info("\n" + "="*60)

    def download_skeleton_model(self, model_key: str) -> bool:
        """下载骨架行为识别模型"""
        if model_key not in self.SKELETON_MODELS:
            logger.error(f"未知骨架模型: {model_key}")
            return False

        info = self.SKELETON_MODELS[model_key]
        filename = f"{model_key}.pth"

        dest_path = os.path.join(self.output_dir, 'weights', filename)

        if os.path.exists(dest_path):
            logger.info(f"模型已存在: {dest_path}")
            return True

        logger.info(f"正在下载 {info['name']}...")
        logger.info(f"URL: {info['url']}")

        return self.download_file(info['url'], dest_path)

    def download_all_skeleton_models(self) -> dict:
        """下载所有骨架模型"""
        results = {}
        for key in self.SKELETON_MODELS.keys():
            logger.info(f"\n[{key}]")
            results[key] = self.download_skeleton_model(key)
        return results


def download_yolov8():
    """使用ultralytics下载YOLOv8"""
    try:
        from ultralytics import YOLO
        
        logger.info("使用ultralytics下载YOLOv8模型...")
        
        # 下载yolov8n
        model = YOLO('yolov8n.pt')
        logger.info("✓ YOLOv8n 下载完成")
        
        return True
    except ImportError:
        logger.error("请先安装ultralytics: pip install ultralytics")
        return False
    except Exception as e:
        logger.error(f"下载失败: {e}")
        return False


def download_insightface():
    """下载InsightFace模型"""
    try:
        logger.info("InsightFace模型会在首次使用时自动下载")
        logger.info("首次运行代码时会自动下载 buffalo_l 模型")
        return True
    except Exception as e:
        logger.error(f"设置失败: {e}")
        return False


def main():
    import argparse

    parser = argparse.ArgumentParser(description='模型下载工具')
    parser.add_argument('-l', '--list', action='store_true', help='列出可用模型')
    parser.add_argument('-d', '--download', help='下载指定模型 (如: yolov8n, st-gcn, agcn-joint)')
    parser.add_argument('-a', '--all', action='store_true', help='下载所有模型')
    parser.add_argument('-o', '--output', default='models', help='输出目录')
    parser.add_argument('--yolov8', action='store_true', help='使用ultralytics下载YOLOv8')
    parser.add_argument('--skeleton', action='store_true', help='下载骨架行为识别模型')
    parser.add_argument('--all-skeleton', action='store_true', help='下载所有骨架模型')

    args = parser.parse_args()

    downloader = ModelDownloader(args.output)

    if args.list:
        downloader.list_models()

    elif args.download:
        # 检查是否是骨架模型
        if args.download in downloader.SKELETON_MODELS:
            downloader.download_skeleton_model(args.download)
        else:
            downloader.download_model(args.download)

    elif args.all:
        downloader.download_all()

    elif args.yolov8:
        download_yolov8()

    elif args.skeleton:
        # 下载指定骨架模型
        if args.download:
            downloader.download_skeleton_model(args.download)
        else:
            downloader.list_skeleton_models()

    elif args.all_skeleton:
        downloader.download_all_skeleton_models()

    else:
        # 默认显示列表
        downloader.list_models()
        print("\n使用方法:")
        print("  python download_models.py -l                    # 列出模型")
        print("  python download_models.py -d yolov8n            # 下载目标检测模型")
        print("  python download_models.py -d st-gcn             # 下载骨架识别模型")
        print("  python download_models.py -a                   # 下载所有模型")
        print("  python download_models.py --all-skeleton       # 下载所有骨架模型")
        print("  python download_models.py --yolov8             # 使用ultralytics下载")


if __name__ == '__main__':
    main()

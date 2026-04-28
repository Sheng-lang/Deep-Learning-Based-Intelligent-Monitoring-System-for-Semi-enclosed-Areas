# -*- coding: utf-8 -*-
"""快速下载骨架行为识别预训练模型"""

import os
import requests
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# 骨架模型配置 (已验证可用)
SKELETON_MODELS = {
    'agcn-joint': {
        'name': 'AGCN Joint (NTU60)',
        'url': 'https://download.openmmlab.com/mmaction/skeleton/2s-agcn/2sagcn_80e_ntu60_xsub_keypoint_3d/2sagcn_80e_ntu60_xsub_keypoint_3d-3bed61ba.pth',
        'description': '自适应图卷积网络(Joint流)，在NTU60数据集达到86.06%准确率',
    },
    'agcn-bone': {
        'name': 'AGCN Bone (NTU60)',
        'url': 'https://download.openmmlab.com/mmaction/skeleton/2s-agcn/2sagcn_80e_ntu60_xsub_bone_3d/2sagcn_80e_ntu60_xsub_bone_3d-278b8815.pth',
        'description': '自适应图卷积网络(Bone流)，在NTU60数据集达到86.89%准确率',
    }
}

OUTPUT_DIR = "e:/DATA/project/0154监控/models/weights"

def download_file(url: str, dest_path: str) -> bool:
    """下载文件并显示进度"""
    try:
        logger.info(f"正在下载: {url}")
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))

        with open(dest_path, 'wb') as f, tqdm(
            desc=dest_path,
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

        logger.info(f"✓ 下载完成: {dest_path}")
        return True

    except Exception as e:
        logger.error(f"✗ 下载失败: {e}")
        if os.path.exists(dest_path):
            os.remove(dest_path)
        return False


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("="*60)
    logger.info("开始下载骨架行为识别预训练模型")
    logger.info("="*60)

    for key, info in SKELETON_MODELS.items():
        filename = f"{key}.pth"
        dest_path = os.path.join(OUTPUT_DIR, filename)

        if os.path.exists(dest_path):
            logger.info(f"模型已存在，跳过: {dest_path}")
            continue

        logger.info(f"\n[{key}] {info['name']}")
        download_file(info['url'], dest_path)

    logger.info("\n" + "="*60)
    logger.info("下载完成！模型保存在: " + OUTPUT_DIR)
    logger.info("="*60)


if __name__ == '__main__':
    main()

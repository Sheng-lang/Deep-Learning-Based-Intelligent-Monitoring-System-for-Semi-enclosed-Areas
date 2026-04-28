# -*- coding: utf-8 -*-
"""
合并训练后的原型向量到系统人脸库

将 train_multi_angle.py 生成的 face_db_trained.pkl
与现有的 face_db.pkl 合并，保留原有人员姓名和权限信息。

用法：
    python scripts/merge_trained_db.py \
        --trained-db data/face_db_multi_angle/face_db_trained.pkl \
        --original-db data/face_db/face_db.pkl \
        --output data/face_db/face_db.pkl

或者直接用训练好的库替换（如果不需要保留原有人员信息）：
    cp data/face_db_multi_angle/face_db_trained.pkl data/face_db/face_db.pkl
"""

import os
import sys
import pickle
import argparse
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def load_trained_db(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def merge_face_dbs(trained_db, original_db):
    """
    合并两个数据库
    trained_db:  训练后的人脸库（包含多角度原型向量）
    original_db: 原始人脸库（包含人员姓名、权限等元信息）
    返回: 合并后的人脸库
    """
    merged = {}
    matched = 0
    unmatched = []

    for person_id, trained_info in trained_db.items():
        if person_id in original_db:
            # 以原始库的人员信息为准，替换特征向量为训练后的原型向量
            merged_info = dict(original_db[person_id])
            merged_info['feature'] = trained_info['feature'].astype(np.float32)
            merged_info['metadata'] = dict(merged_info.get('metadata', {}))
            merged_info['metadata']['source'] = 'multi_angle_trained'
            merged_info['metadata']['trained_feature'] = True
            merged[person_id] = merged_info
            matched += 1
            logger.info(f"  ✓ {person_id} ({trained_info.get('name', 'N/A')}): 特征已更新")
        else:
            # 训练库中有但原始库中没有的人员，直接加入
            merged[person_id] = {
                'feature': trained_info['feature'].astype(np.float32),
                'name': trained_info.get('name', f'Person_{person_id}'),
                'permission_level': trained_info.get('permission_level', 1),
                'registered_at': trained_info.get('registered_at', 0),
                'metadata': {
                    'source': 'multi_angle_trained',
                    'new_person': True,
                    'trained_feature': True,
                }
            }
            unmatched.append(person_id)
            logger.warning(f"  ! {person_id} ({trained_info.get('name', 'N/A')}): 原始库中不存在，已加入")

    logger.info(f"\n合并完成: {matched} 人已更新, {len(unmatched)} 人为新增")
    return merged


def main():
    parser = argparse.ArgumentParser(description='合并训练后的人脸库到系统')
    parser.add_argument('--trained-db', type=str,
                       default='data/face_db_multi_angle/face_db_trained.pkl',
                       help='训练后的人脸库路径')
    parser.add_argument('--original-db', type=str,
                       default='data/face_db/face_db.pkl',
                       help='原始系统人脸库路径')
    parser.add_argument('--output', type=str,
                       default='data/face_db/face_db.pkl',
                       help='合并后输出路径')
    parser.add_argument('--dry-run', action='store_true',
                       help='仅显示合并结果，不写入文件')
    args = parser.parse_args()

    # 加载训练后的库
    if not os.path.exists(args.trained_db):
        logger.error(f"训练后的人脸库不存在: {args.trained_db}")
        logger.info("请先运行: python scripts/train_multi_angle.py --data-dir data/face_db_multi_angle --update-db")
        sys.exit(1)
    trained_db = load_trained_db(args.trained_db)
    logger.info(f"加载训练后的人脸库: {args.trained_db} ({len(trained_db)} 人)")

    # 加载原始库
    if os.path.exists(args.original_db):
        with open(args.original_db, 'rb') as f:
            original_db = pickle.load(f)
        logger.info(f"加载原始人脸库: {args.original_db} ({len(original_db)} 人)")
    else:
        logger.warning(f"原始人脸库不存在: {args.original_db}，将使用训练库的元信息")
        original_db = {}

    # 合并
    logger.info("\n合并信息:")
    merged_db = merge_face_dbs(trained_db, original_db)

    if args.dry_run:
        logger.info("\n[DRY RUN] 未写入文件")
        return

    # 备份原库
    if os.path.exists(args.output):
        backup_path = args.output + '.bak'
        with open(args.output, 'rb') as f:
            backup = f.read()
        with open(backup_path, 'wb') as f:
            f.write(backup)
        logger.info(f"已备份原库: {backup_path}")

    # 保存合并后的库
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'wb') as f:
        pickle.dump(merged_db, f)
    logger.info(f"\n✓ 已保存合并后的人脸库: {args.output}")
    logger.info(f"  共 {len(merged_db)} 人")

    # 验证保存的数据
    with open(args.output, 'rb') as f:
        verify = pickle.load(f)
    sample = next(iter(verify.values()))
    feat = sample.get('feature')
    logger.info(f"  特征维度: {len(feat)}, 首位: {feat[0]:.6f}")
    logger.info("\n合并成功！重启服务后即可使用多角度识别功能。")


if __name__ == '__main__':
    main()

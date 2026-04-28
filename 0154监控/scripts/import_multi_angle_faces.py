# -*- coding: utf-8 -*-
"""
多角度人脸数据集导入脚本
将 df-face 数据集导入为可训练的格式，并构建 face_db

数据集结构：
  /path/to/df-face/
    vertical+0/    # 垂直角度 0°
      horizon+0/   # 水平角度 0°
        personne01146+0+0.jpg   # personne[ID][img_id]+[v_angle]+[h_angle].jpg
      horizon+15/  ...
    vertical+15/
      ...

每个角度组合有 15 人 × 2 张图 = 30 张
总计约 1591 张

用法：
    python scripts/import_multi_angle_faces.py --data-dir /Users/y/Desktop/df-face --output-dir data/face_db_multi_angle
"""

import os
import sys
import argparse
import cv2
import numpy as np
import pickle
import logging
from pathlib import Path
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def parse_filename(filename):
    """从文件名解析人员ID和角度信息

    例: personne01146+0+0.jpg   -> personne[person_id][img_id]+[v_angle]+[h_angle].jpg
        personne01140+0-90.jpg  -> personne[person_id][img_id]+[v_angle]-[h_angle].jpg
        personne15152+90-45.jpg -> personne[person_id][img_id]+[v_angle]-[h_angle].jpg
    """
    import re
    name = os.path.splitext(filename)[0]

    # 使用正则提取：前缀 + v_angle [+/-] h_angle
    m = re.match(r'^personne(\d+)(\+|-)(\d+)(\+|-)(\d+)$', name)
    if not m:
        return None

    # m.group(1) = digits like 01146 (前2位是person_id，后3位是img_id)
    # m.group(2) = v_sign, m.group(3) = v_angle
    # m.group(4) = h_sign, m.group(5) = h_angle
    digits = m.group(1)
    person_id = int(digits[:2])  # 前两位是人员编号
    v_sign = m.group(2)
    v_angle = int(v_sign + m.group(3))  # +0 或 -0
    h_sign = m.group(4)
    h_angle = int(h_sign + m.group(5))  # +45 或 -90

    return {
        'person_id': person_id,
        'v_angle': v_angle,
        'h_angle': h_angle,
        'filename': filename
    }


def scan_dataset(data_dir):
    """扫描整个数据集，返回 {person_id: [(image_path, v_angle, h_angle), ...]}"""
    print(f"扫描数据集: {data_dir}")

    # 垂直角度目录
    vertical_angles = ['vertical+0', 'vertical+15', 'vertical+30', 'vertical+60', 'vertical+90']

    # 水平角度目录
    horizontal_angles = [
        'horizon+0', 'horizon+15', 'horizon+30', 'horizon+45',
        'horizon+60', 'horizon+75', 'horizon+90',
        'horizon-15', 'horizon-30', 'horizon-45',
        'horizon-60', 'horizon-75', 'horizon-90'
    ]

    all_samples = defaultdict(list)  # person_id -> list of (path, v_angle, h_angle)
    total_images = 0
    skipped = 0

    for v_dir in vertical_angles:
        v_path = os.path.join(data_dir, v_dir)
        if not os.path.isdir(v_path):
            logger.warning(f"跳过不存在的目录: {v_path}")
            continue

        for h_dir in horizontal_angles:
            h_path = os.path.join(v_path, h_dir)
            if not os.path.isdir(h_path):
                continue

            # 解析垂直角度
            v_angle = int(v_dir.replace('vertical+', ''))

            # 解析水平角度
            h_angle = int(h_dir.replace('horizon+', '').replace('horizon-', '-'))

            files = [f for f in os.listdir(h_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

            for filename in files:
                info = parse_filename(filename)
                if info is None:
                    skipped += 1
                    continue

                full_path = os.path.join(h_path, filename)
                person_id = info['person_id']
                all_samples[person_id].append({
                    'path': full_path,
                    'v_angle': v_angle,
                    'h_angle': h_angle,
                    'filename': filename
                })
                total_images += 1

    # 按person_id排序输出
    logger.info(f"共扫描到 {total_images} 张图片，{len(all_samples)} 个人")
    logger.info(f"每人图片数量: {', '.join(f'P{k}:{len(v)}' for k, v in sorted(all_samples.items()))}")
    if skipped:
        logger.warning(f"跳过 {skipped} 个无法解析的文件")

    return dict(all_samples)


def align_face(image, landmarks, image_size=112):
    """
    使用5点人脸对齐将人脸标准化到统一尺寸和姿态
    基于 InsightFace 的预处理方式
    """
    from skimage import transform as st

    # 标准5点（参考：左眼、右眼、鼻尖、左嘴角、右嘴角）
    dst = np.array([
        [30.2946, 51.6963],
        [65.5318, 51.5014],
        [48.0252, 71.7366],
        [33.5493, 92.3655],
        [62.7299, 92.2041]
    ], dtype=np.float32)

    if image_size != 112:
        scale = image_size / 112.0
        dst *= scale

    # 使用 landmarks（如果有的话）
    if landmarks is not None and len(landmarks) >= 5:
        src = np.array(landmarks[:5], dtype=np.float32)
    else:
        # 使用 MTCNN 备选检测，或跳过对齐
        return None

    # 相似变换 + 裁剪
    tform = st.SimilarityTransform()
    tform.estimate(src, dst)
    M = tform.params[:2, :]
    aligned = cv2.warpAffine(image, M, (image_size, image_size),
                             borderValue=0.0, flags=cv2.INTER_LINEAR)
    return aligned


def detect_and_crop_face(image, face_analyzer, min_size=40):
    """
    使用 InsightFace 检测并裁剪人脸，同时提取特征（一次完成）
    返回: list of {'crop', 'embedding', 'bbox', 'landmarks', 'score'}
    """
    try:
        faces = face_analyzer.get(image)
    except Exception:
        return []

    results = []
    for face in faces:
        bbox = face.bbox.astype(int)
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1

        # 过滤过小的人脸
        if w < min_size or h < min_size:
            continue

        # 添加边距
        margin = 0.2
        mx, my = int(w * margin), int(h * margin)
        x1 = max(0, x1 - mx)
        y1 = max(0, y1 - my)
        x2 = min(image.shape[1], x2 + mx)
        y2 = min(image.shape[0], y2 + my)

        crop = image[y1:y2, x1:x2]
        landmarks = face.kps.astype(int).tolist() if hasattr(face, 'kps') else None
        embedding = getattr(face, 'embedding', None)
        score_val = getattr(face, 'score', None)
        score = float(score_val) if score_val is not None else 1.0

        results.append({
            'crop': crop,
            'embedding': np.asarray(embedding, dtype=np.float32) if embedding is not None else None,
            'bbox': bbox,
            'landmarks': landmarks,
            'score': score
        })

    return results


def preprocess_dataset(samples, face_analyzer, align=True, image_size=112):
    """
    预处理：检测人脸 + 对齐 + 提取特征（一遍完成）
    返回 {person_id: [{'embedding', 'crop', 'path', 'v_angle', 'h_angle', 'bbox'}, ...]}
    """
    from skimage import transform as st

    # 标准5点（ArcFace 对齐模板）
    dst = np.array([
        [30.2946, 51.6963],
        [65.5318, 51.5014],
        [48.0252, 71.7366],
        [33.5493, 92.3655],
        [62.7299, 92.2041]
    ], dtype=np.float32)
    if image_size != 112:
        dst = dst * (image_size / 112.0)

    processed = defaultdict(list)
    total = sum(len(v) for v in samples.values())
    current = 0
    failed = 0

    for person_id, items in sorted(samples.items()):
        for item in items:
            current += 1
            if current % 100 == 0:
                print(f"\r预处理进度: {current}/{total} ({100*current//total}%)", end='', flush=True)

            image = cv2.imread(item['path'])
            if image is None:
                failed += 1
                continue

            # 一遍检测+提取（已复用 embedding）
            face_results = detect_and_crop_face(image, face_analyzer)
            if not face_results:
                failed += 1
                continue

            # 取最大的人脸
            face_results.sort(
                key=lambda x: (x['bbox'][2]-x['bbox'][0]) * (x['bbox'][3]-x['bbox'][1]),
                reverse=True
            )
            best = face_results[0]

            crop = best['crop']
            embedding = best['embedding']
            landmarks = best['landmarks']

            # 如果预提取的 embedding 有效，直接使用；否则跳过
            if embedding is None or len(embedding) == 0:
                failed += 1
                continue

            # 对齐人脸（生成可视化图用，这里不用于特征提取）
            if align and landmarks:
                try:
                    aligned = align_face(crop, landmarks, image_size)
                    if aligned is not None:
                        crop = aligned
                    else:
                        crop = cv2.resize(crop, (image_size, image_size))
                except Exception:
                    crop = cv2.resize(crop, (image_size, image_size))
            else:
                crop = cv2.resize(crop, (image_size, image_size))

            processed[person_id].append({
                'embedding': embedding,   # 512-dim ArcFace 向量（直接用）
                'crop': crop,             # 对齐后人脸图（用于可视化）
                'path': item['path'],
                'v_angle': item['v_angle'],
                'h_angle': item['h_angle'],
                'bbox': best['bbox'],
                'score': best['score']
            })

    print(f"\r预处理完成: {sum(len(v) for v in processed.values())} 张，失败 {failed} 张")
    return processed


def extract_features_batch(processed_data, face_analyzer):
    """
    从预处理结果中读取已提取的 embedding
    （已在 preprocess_dataset 中一次性完成检测+提取）
    """
    all_features = {}
    total = sum(len(v) for v in processed_data.values())
    current = 0

    for person_id, items in sorted(processed_data.items()):
        features = []
        for item in items:
            current += 1
            if current % 200 == 0:
                print(f"\r特征整理进度: {current}/{total}", end='', flush=True)

            emb = item.get('embedding')
            if emb is not None and len(emb) > 0:
                features.append(np.asarray(emb, dtype=np.float32))

        if features:
            all_features[person_id] = {
                'features': features,
                'count': len(features),
                'sample_count': len(items),
                'v_angles': list(set(item['v_angle'] for item in items)),
                'h_angles': list(set(item['h_angle'] for item in items))
            }
            logger.info(f"P{person_id:02d}: {len(features)}/{len(items)} 特征向量成功提取")

    print(f"\r特征整理完成: {sum(len(v['features']) for v in all_features.values())} 个")
    return all_features


def compute_prototype_features(all_features, method='mean'):
    """
    为每个人计算原型特征向量（用于提升多角度识别能力）

    method:
        'mean': 算术平均
        'median': 中位数
        'max_margin': 选择角度覆盖最广的特征向量
    """
    prototypes = {}

    for person_id, info in all_features.items():
        feats = np.array(info['features'])  # (N, 512)
        if len(feats) == 0:
            continue

        if method == 'mean':
            prototype = np.mean(feats, axis=0)
        elif method == 'median':
            prototype = np.median(feats, axis=0)
        elif method == 'max_margin':
            # 选与类中心距离最大的（最能代表该类的判别性特征）
            center = np.mean(feats, axis=0)
            dists = np.linalg.norm(feats - center, axis=1)
            best_idx = np.argmax(dists)
            prototype = feats[best_idx]
        else:
            prototype = np.mean(feats, axis=0)

        # L2 归一化（ArcFace 特征本身已归一化）
        prototype = prototype / (np.linalg.norm(prototype) + 1e-8)

        prototypes[person_id] = prototype.astype(np.float32)

    logger.info(f"计算了 {len(prototypes)} 个原型特征向量 (method={method})")
    return prototypes


def save_face_database(prototypes, output_path, name_map=None):
    """
    保存人脸数据库为 pickle 格式，供 FaceRecognizer 使用
    """
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    face_db = {}
    for person_id, feature in prototypes.items():
        name = name_map.get(person_id, f"Person_{person_id:02d}") if name_map else f"Person_{person_id:02d}"
        face_db[str(person_id)] = {
            'feature': feature,
            'name': name,
            'permission_level': 1,
            'registered_at': 0,
            'metadata': {
                'source': 'multi_angle_dataset',
                'num_angles_covered': len(feature),  # 简化，实际存的是向量
            }
        }

    with open(output_path, 'wb') as f:
        pickle.dump(face_db, f)

    logger.info(f"人脸数据库已保存: {output_path} ({len(face_db)} 人)")
    return face_db


def save_all_features(features_dict, output_path):
    """保存所有多角度特征，供后续训练使用"""
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    # 转为numpy数组便于训练
    all_person_ids = sorted(features_dict.keys())
    all_features = []
    all_labels = []

    for pid in all_person_ids:
        for feat in features_dict[pid]['features']:
            all_features.append(feat)
            all_labels.append(pid)

    X = np.array(all_features, dtype=np.float32)  # (N, 512)
    y = np.array(all_labels, dtype=np.int64)       # (N,)

    data = {
        'features': X,
        'labels': y,
        'person_ids': all_person_ids,
        'num_classes': len(all_person_ids),
        'total_samples': len(X),
    }

    with open(output_path, 'wb') as f:
        pickle.dump(data, f)

    logger.info(f"全量特征已保存: {output_path}")
    logger.info(f"  - 样本数: {X.shape[0]}, 维度: {X.shape[1]}, 类别: {X.shape[0]}")
    return data


def main():
    parser = argparse.ArgumentParser(description='导入多角度人脸数据集')
    parser.add_argument('--data-dir', type=str, required=True, help='df-face 数据集根目录')
    parser.add_argument('--output-dir', type=str, default='data/face_db_multi_angle', help='输出目录')
    parser.add_argument('--skip-detection', action='store_true', help='跳过人脸检测，直接使用原图')
    parser.add_argument('--no-align', action='store_true', help='不对齐人脸')
    parser.add_argument('--image-size', type=int, default=112, help='对齐后图像尺寸')
    parser.add_argument('--method', type=str, default='mean', choices=['mean', 'median', 'max_margin'],
                        help='原型特征计算方法')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1. 扫描数据集
    samples = scan_dataset(args.data_dir)

    # 2. 人脸检测 & 预处理
    if args.skip_detection:
        # 跳过对齐但仍然做检测+特征提取（直接传全图，不预裁剪）
        logger.info("初始化 InsightFace 人脸分析器（无对齐模式）...")
        from insightface.app import FaceAnalysis
        providers = ['CPUExecutionProvider']
        face_analyzer = FaceAnalysis(name='buffalo_l', providers=providers)
        face_analyzer.prepare(ctx_id=0, det_size=(640, 640))
        processed = preprocess_dataset(samples, face_analyzer,
                                       align=False,
                                       image_size=args.image_size)
    else:
        # 完整流程：检测 + 对齐 + 提取特征（一遍完成）
        logger.info("初始化 InsightFace 人脸分析器（对齐模式）...")
        from insightface.app import FaceAnalysis
        providers = ['CPUExecutionProvider']
        face_analyzer = FaceAnalysis(name='buffalo_l', providers=providers)
        face_analyzer.prepare(ctx_id=0, det_size=(640, 640))
        processed = preprocess_dataset(samples, face_analyzer,
                                       align=not args.no_align,
                                       image_size=args.image_size)

    if not processed:
        logger.error("没有处理到任何图片！")
        sys.exit(1)

    # 3. 特征提取（已在 preprocess_dataset 中一次性完成）
    logger.info("整理特征向量...")
    all_features = extract_features_batch(processed, face_analyzer)

    # 4. 计算原型特征
    prototypes = compute_prototype_features(all_features, method=args.method)

    # 5. 保存人脸数据库
    db_path = os.path.join(args.output_dir, 'face_db_multi_angle.pkl')
    # 人名映射（可自定义）
    name_map = {i: f"员工{i:02d}" for i in range(1, 16)}
    save_face_database(prototypes, db_path, name_map)

    # 6. 保存全量特征（供训练使用）
    features_path = os.path.join(args.output_dir, 'all_features.pkl')
    save_all_features(all_features, features_path)

    # 7. 生成统计报告
    report_path = os.path.join(args.output_dir, 'import_report.txt')
    with open(report_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("多角度人脸数据集导入报告\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"数据集目录: {args.data_dir}\n")
        f.write(f"输出目录: {args.output_dir}\n\n")
        f.write("每人图片统计:\n")
        f.write("-" * 40 + "\n")
        for pid in sorted(all_features.keys()):
            info = all_features[pid]
            f.write(f"  人员 {pid:02d}: {info['sample_count']} 张原始图, "
                    f"{info['count']} 个特征向量\n")
            f.write(f"    垂直角度: {sorted(info['v_angles'])}\n")
            f.write(f"    水平角度: {sorted(info['h_angles'])}\n")
        f.write(f"\n总计: {len(all_features)} 人, "
                f"{sum(v['count'] for v in all_features.values())} 个特征向量\n")
        f.write(f"原型方法: {args.method}\n")

    logger.info(f"导入报告已保存: {report_path}")
    print(f"\n完成！人脸数据库: {db_path}")
    print("接下来可运行 train_multi_angle.py 进一步优化模型")


if __name__ == '__main__':
    main()

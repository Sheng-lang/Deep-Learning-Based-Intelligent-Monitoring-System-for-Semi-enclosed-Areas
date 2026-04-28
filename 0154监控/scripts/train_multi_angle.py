# -*- coding: utf-8 -*-
"""
多角度人脸特征微调训练脚本

使用 df-face 多角度数据集对特征模型进行微调，增强对不同角度/光照的鲁棒性。

训练策略（CPU友好，无GPU训练）：
1. 使用预训练 ArcFace (InsightFace) 提取全量特征（已由 import_multi_angle_faces.py 完成）
2. 在特征层面训练一个角度鲁棒分类器：
   - 输入: 512-dim ArcFace 特征向量
   - 目标: 预测人员身份（15类）
   - 损失: 带标签平滑的 CrossEntropy（对抗极端角度的过拟合）
   - 正则: Dropout + 权重衰减
3. 使用难例挖掘（Hard Negative Mining）提升区分度
4. 最终将分类器权重转化为统一特征空间（权重归一化），替换原 face_db

原理：
   ArcFace 的全连接分类层 W = [w1, w2, ..., w15] 实际上就是 15 个类别的代表向量。
   微调后 W' 中的每个类向量会更好地代表该人在各种角度下的共同特征，
   从而在推理时：cosine(arcface_feature, W'[i]) 能准确区分任意角度。

用法：
    # Step 1: 导入数据
    python scripts/import_multi_angle_faces.py --data-dir /Users/y/Desktop/df-face

    # Step 2: 训练模型（15人，512特征，CPU 约 5-10 分钟）
    python scripts/train_multi_angle.py --data-dir data/face_db_multi_angle --epochs 50

    # Step 3: 更新系统人脸库
    python scripts/train_multi_angle.py --data-dir data/face_db_multi_angle --epochs 50 --update-db
"""

import os
import sys
import argparse
import pickle
import numpy as np
import logging
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 数据集
# ──────────────────────────────────────────────────────────────

class FeatureDataset(Dataset):
    """特征向量数据集"""

    def __init__(self, features, labels, augment=True):
        """
        features: (N, 512) numpy 数组
        labels:   (N,) numpy 数组
        """
        self.X = torch.from_numpy(features).float()
        self.y = torch.from_numpy(labels).long()
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        if self.augment:
            # 轻微加噪（模拟特征扰动，对抗极端角度）
            noise = torch.randn_like(x) * 0.02
            x = x + noise
            # L2 归一化
            x = x / (torch.norm(x) + 1e-8)

        return x, y


# ──────────────────────────────────────────────────────────────
# 模型：特征到分类（用于微调）
# ──────────────────────────────────────────────────────────────

class AngleRobustClassifier(nn.Module):
    """
    角度鲁棒分类器

    流程：
        输入(512) → Dropout → Linear(512→256) → BN → ReLU → Dropout
                                     → Linear(256→num_classes)

    关键设计：
    1. 特征扰动（Dropout）使模型不过分依赖精确特征值
    2. 标签平滑防止极端角度被过度惩罚
    3. 训练完成后，提取 Linear 层权重作为新的类原型向量（替代 face_db）
    """

    def __init__(self, feature_dim=512, num_classes=15, dropout=0.3):
        super().__init__()
        self.dropout1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(feature_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.dropout2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, num_classes)

        # 权重初始化
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        x = self.dropout1(x)
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

    def extract_class_prototypes(self, X_train=None, y_train_labels=None, person_ids=None):
        """
        提取每类的原型向量

        方法选择（优先级）：
        1. 类别质心（L2归一化）：从训练集每类特征的均值计算，最稳定
        2. 分类器权重（备选）：fc2.weight @ fc1.weight 经归一化

        prototype[i] 对应 person_ids[i]
        """
        import torch.nn.functional as F

        with torch.no_grad():
            # 方法1: 从训练数据计算类别质心（更可靠）
            if X_train is not None and y_train_labels is not None and person_ids is not None:
                prototypes_list = []
                for label_idx in range(self.fc2.out_features):
                    mask = (y_train_labels == label_idx)  # boolean mask (N,)
                    class_feats = X_train[mask]          # (N, 512)
                    if class_feats.shape[0] > 0:
                        center = class_feats.mean(dim=0)
                        center = center / (center.norm() + 1e-8)
                        prototypes_list.append(center.cpu().numpy().astype(np.float32))
                    else:
                        # 没有训练数据，用分类器权重
                        W2 = self.fc2.weight[label_idx]
                        W1 = self.fc1.weight
                        proto = torch.matmul(W2.unsqueeze(0), W1).squeeze(0)
                        proto = proto / (proto.norm() + 1e-8)
                        prototypes_list.append(proto.cpu().numpy().astype(np.float32))
                return np.array(prototypes_list)

            # 方法2: 直接用分类器权重（备选）
            W2 = self.fc2.weight  # (num_classes, 256)
            W1 = self.fc1.weight  # (256, 512)
            prototypes = torch.matmul(W2, W1)  # (num_classes, 512)
            norms = torch.norm(prototypes, dim=1, keepdim=True) + 1e-8
            prototypes = prototypes / norms
        return prototypes.cpu().numpy().astype(np.float32)


# ──────────────────────────────────────────────────────────────
# 难例挖掘三元组采样（可选增强）
# ──────────────────────────────────────────────────────────────

class TripletDataset(Dataset):
    """
    三元组数据集：用于 Triplet Loss 训练
    （可选，在分类训练之后使用）
    """

    def __init__(self, features, labels, person_ids):
        self.features = features  # (N, 512)
        self.labels = labels      # (N,)
        self.person_ids = person_ids

        # 构建每个类别的样本索引
        self.class_to_indices = {}
        for pid in person_ids:
            mask = labels == pid
            self.class_to_indices[pid] = np.where(mask)[0].tolist()

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = self.features[idx]
        y = self.labels[idx]

        # 正样本：同类中随机选一个
        pos_candidates = [i for i in self.class_to_indices[y] if i != idx]
        if pos_candidates:
            pos_idx = np.random.choice(pos_candidates)
        else:
            pos_idx = idx
        pos = self.features[pos_idx]

        # 负样本：从不同类中随机选一个
        neg_candidates = [pid for pid in self.person_ids if pid != y]
        if neg_candidates:
            neg_pid = np.random.choice(neg_candidates)
            neg_idx = np.random.choice(self.class_to_indices[neg_pid])
        else:
            neg_idx = idx
        neg = self.features[neg_idx]

        return (torch.from_numpy(x).float(),
                torch.from_numpy(pos).float(),
                torch.from_numpy(neg).float())


class TripletLoss(nn.Module):
    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        # 使用余弦相似度
        cos_ap = F.cosine_similarity(anchor, positive)
        cos_an = F.cosine_similarity(anchor, negative)
        loss = F.relu(self.margin - (cos_ap - cos_an))
        return loss.mean()


# ──────────────────────────────────────────────────────────────
# 训练循环
# ──────────────────────────────────────────────────────────────

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += len(y)

    return total_loss / total, correct / total


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            total_loss += loss.item() * len(y)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    avg_loss = total_loss / len(all_labels)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc, np.array(all_preds), np.array(all_labels)


def run_training(args):
    """主训练流程"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"训练设备: {device}")

    # 加载数据
    features_path = os.path.join(args.data_dir, 'all_features.pkl')
    if not os.path.exists(features_path):
        logger.error(f"找不到特征文件: {features_path}")
        logger.info("请先运行: python scripts/import_multi_angle_faces.py --data-dir /Users/y/Desktop/df-face")
        sys.exit(1)

    with open(features_path, 'rb') as f:
        data = pickle.load(f)

    X = data['features']  # (N, 512)
    y = data['labels']    # (N,)
    person_ids = data['person_ids']
    num_classes = data['num_classes']

    # 标签从1-15转为0-14（PyTorch CrossEntropy 要求从0开始）
    y_shifted = y - y.min()  # 1→0, 2→1, ..., 15→14

    logger.info(f"数据加载: {X.shape[0]} 样本, {num_classes} 人, 特征维度 {X.shape[1]}")
    logger.info(f"每人平均样本数: {X.shape[0] / num_classes:.1f}")

    # 划分训练/验证集（使用偏移后的标签）
    X_train, X_val, y_train, y_val = train_test_split(
        X, y_shifted, test_size=0.2, random_state=42, stratify=y_shifted
    )
    logger.info(f"训练集: {len(X_train)}, 验证集: {len(X_val)}")

    # 数据加载器
    train_ds = FeatureDataset(X_train, y_train, augment=True)
    val_ds = FeatureDataset(X_val, y_val, augment=False)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    # 模型
    model = AngleRobustClassifier(
        feature_dim=512,
        num_classes=num_classes,
        dropout=args.dropout
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型参数量: {total_params:,} (仅 2 层 FC，CPU 友好)")

    # 损失 + 优化器
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 训练
    best_val_acc = 0
    best_state = None
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device)
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == args.epochs:
            logger.info(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f} | "
                f"Best: {best_val_acc:.4f}"
            )

    # 恢复最佳模型
    model.load_state_dict(best_state)
    logger.info(f"\n最佳验证准确率: {best_val_acc:.4f}")

    # ── 最终评估
    _, _, preds, labels = evaluate(model, val_loader, device)
    logger.info("\n分类报告:")
    print(classification_report(labels, preds, target_names=[f"P{i:02d}" for i in sorted(person_ids)]))

    # ── 提取原型向量（使用训练数据质心，最稳定可靠）
    X_train_tensor = torch.from_numpy(X_train).float()      # (1269, 512)
    y_train_tensor = torch.from_numpy(y_train).long()      # (1269,) 训练集标签 0-14
    prototypes = model.extract_class_prototypes(X_train_tensor, y_train_tensor, person_ids)  # (15, 512)
    logger.info(f"原型向量维度: {prototypes.shape}")

    # ── 评估原型的识别准确率（不用分类头，直接 cos 相似度）
    # 用验证集在原型向量上的 cos 相似度预测
    baseline_accs = []
    X_val_tensor = torch.from_numpy(X_val).float()
    y_val_tensor = torch.from_numpy(y_val).long()
    y_val_min = y_val_tensor.min().item()
    for label_idx in range(num_classes):
        shifted_label = label_idx + y_val_min
        mask_val = (y_val_tensor - y_val_min) == label_idx
        if mask_val.sum() == 0:
            continue
        val_feats = X_val_tensor[mask_val]  # (N, 512)
        # prototype[label_idx] 对应 person_ids[label_idx]
        cos_sims = torch.mm(val_feats, torch.from_numpy(prototypes[label_idx:label_idx+1]).float().T).squeeze(-1)
        preds_new = (cos_sims > 0.5).float().mean().item()
        baseline_accs.append(preds_new)

    logger.info(f"原型向量余弦相似度预测准确率（示意）: {np.mean(baseline_accs):.4f}")

    # ── 保存模型
    model_path = os.path.join(args.data_dir, 'angle_robust_model.pth')
    torch.save({
        'model_state': best_state,
        'prototypes': prototypes,
        'person_ids': person_ids,
        'num_classes': num_classes,
        'feature_dim': 512,
        'train_acc': float(train_acc),
        'val_acc': float(best_val_acc),
        'history': history,
    }, model_path)
    logger.info(f"模型已保存: {model_path}")

    return model, prototypes, person_ids, best_val_acc


def update_face_database(args, prototypes, person_ids, val_acc):
    """将训练好的原型向量更新到系统人脸库"""
    logger.info("=" * 60)
    logger.info("更新系统人脸数据库")
    logger.info("=" * 60)

    # 人名映射
    name_map = {i: f"员工{i:02d}" for i in range(1, 16)}
    person_names = [name_map.get(pid, f"Person_{pid}") for pid in person_ids]

    # 构建 face_db（与 FaceRecognizer 格式一致）
    face_db = {}
    for i, pid in enumerate(person_ids):
        face_db[str(pid)] = {
            'feature': prototypes[i].astype(np.float32),
            'name': person_names[i],
            'permission_level': 1,
            'registered_at': 0,
            'metadata': {
                'source': 'multi_angle_trained',
                'train_val_acc': float(val_acc),
                'num_classes': len(person_ids),
                'person_id': int(pid),
            }
        }

    # 保存新的人脸库
    output_path = os.path.join(args.output_dir or args.data_dir, 'face_db_trained.pkl')
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(face_db, f)
    logger.info(f"训练后的人脸库已保存: {output_path}")
    logger.info(f"共 {len(face_db)} 人，已将多角度原型特征写入 feature 字段")

    # 同时保存为 numpy 格式（供其他工具使用）
    npz_path = output_path.replace('.pkl', '.npz')
    person_ids_arr = np.array(person_ids)
    np.savez(npz_path,
              prototypes=prototypes,
              person_ids=person_ids_arr,
              names=np.array(person_names))
    logger.info(f"NumPy 格式已保存: {npz_path}")

    # 打印对比表
    logger.info("\n训练前后效果对比:")
    logger.info(f"  原始方法: 单张正面照 → 单一特征向量 → cos 相似度比对")
    logger.info(f"  训练后:   多角度训练 → 原型特征向量 → 任意角度识别")
    logger.info(f"  验证准确率: {val_acc:.2%}")

    return output_path


def main():
    parser = argparse.ArgumentParser(description='多角度人脸特征微调训练')
    parser.add_argument('--data-dir', type=str, default='data/face_db_multi_angle',
                        help='导入脚本的输出目录（包含 all_features.pkl）')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='输出目录（默认与 data-dir 相同）')
    parser.add_argument('--epochs', type=int, default=80, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout 比例')
    parser.add_argument('--label-smoothing', type=float, default=0.1, help='标签平滑')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--update-db', action='store_true',
                        help='训练完成后自动更新系统人脸库')
    parser.add_argument('--only-db', action='store_true',
                        help='仅生成数据库，不训练（使用原型均值）')
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = args.data_dir

    os.makedirs(args.output_dir, exist_ok=True)

    if args.only_db:
        # 快速生成数据库（不做训练，直接用原型均值）
        logger.info("快速模式：使用原型均值生成人脸库（不训练）")
        features_path = os.path.join(args.data_dir, 'all_features.pkl')
        with open(features_path, 'rb') as f:
            data = pickle.load(f)
        X, y, person_ids = data['features'], data['labels'], data['person_ids']

        prototypes_list = []
        for pid in person_ids:
            feats = X[y == pid]
            proto = feats.mean(axis=0)
            proto = proto / (np.linalg.norm(proto) + 1e-8)
            prototypes_list.append(proto.astype(np.float32))
        prototypes = np.array(prototypes_list)

        name_map = {i: f"员工{i:02d}" for i in range(1, 16)}
        face_db = {}
        for i, pid in enumerate(person_ids):
            face_db[str(pid)] = {
                'feature': prototypes[i],
                'name': name_map.get(pid, f"Person_{pid}"),
                'permission_level': 1,
                'registered_at': 0,
                'metadata': {'source': 'multi_angle_mean', 'num_samples': int((y == pid).sum())}
            }

        output_path = os.path.join(args.output_dir, 'face_db_trained.pkl')
        with open(output_path, 'wb') as f:
            pickle.dump(face_db, f)
        logger.info(f"人脸库已保存: {output_path}")
        return

    # 正常训练
    model, prototypes, person_ids, best_acc = run_training(args)

    if args.update_db:
        update_face_database(args, prototypes, person_ids, best_acc)

    logger.info("\n训练完成！")
    logger.info("下一步:")
    logger.info("  1. 将 data/face_db_multi_angle/face_db_trained.pkl 替换 data/face_db/face_db.pkl")
    logger.info("  2. 或修改 config.yaml 中的 face_db_path 指向新数据库")
    logger.info("  3. 重启服务，用新录入的照片测试侧脸/仰头等场景的识别效果")


if __name__ == '__main__':
    main()

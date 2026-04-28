# -*- coding: utf-8 -*-
"""
改进的行为识别模型训练脚本
使用增强的LSTM模型 + 数据增强
"""

import os
import sys
import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Dataset as BaseDataset
from pathlib import Path
import random

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AugmentedBehaviorDataset(BaseDataset):
    """增强的行为识别数据集"""
    
    def __init__(self, base_dataset, augment=True):
        self.base_dataset = base_dataset
        self.augment = augment
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        sequence, label = self.base_dataset[idx]
        
        if self.augment and random.random() < 0.5:
            sequence = self._augment_sequence(sequence.numpy())
            sequence = torch.from_numpy(sequence)
        
        return sequence, label
    
    def _augment_sequence(self, sequence):
        """数据增强"""
        # sequence: (30, 34)
        
        # 1. 添加噪声
        if random.random() < 0.3:
            noise = np.random.normal(0, 0.02, sequence.shape).astype(np.float32)
            sequence = sequence + noise
        
        # 2. 时间扭曲
        if random.random() < 0.3:
            warp = random.uniform(0.8, 1.2)
            t = np.linspace(0, 1, sequence.shape[0])
            t_warp = t ** warp
            indices = (t_warp * (sequence.shape[0] - 1)).astype(int)
            indices = np.clip(indices, 0, sequence.shape[0] - 1)
            sequence = sequence[indices]
        
        # 3. 随机缩放
        if random.random() < 0.3:
            scale = random.uniform(0.9, 1.1)
            sequence = sequence * scale
        
        # 4. 随机翻转（左右对称）
        if random.random() < 0.2:
            # 交换左右对称的关键点
            left_indices = [2, 3, 4, 8, 9, 10, 14, 16]
            right_indices = [5, 6, 7, 11, 12, 13, 15, 17]
            seq_copy = sequence.copy()
            for l, r in zip(left_indices, right_indices):
                l_idx = (l - 1) * 2
                r_idx = (r - 1) * 2
                sequence[:, l_idx:l_idx+2], sequence[:, r_idx:r_idx+2] = \
                    seq_copy[:, r_idx:r_idx+2].copy(), seq_copy[:, l_idx:l_idx+2].copy()
        
        return sequence


class AttentionLayer(nn.Module):
    """注意力层"""
    
    def __init__(self, hidden_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, lstm_output):
        attn_weights = self.attention(lstm_output)
        attn_weights = F.softmax(attn_weights, dim=1)
        context = torch.sum(attn_weights * lstm_output, dim=1)
        return context


class ImprovedBehaviorLSTM(nn.Module):
    """改进的LSTM行为识别模型"""
    
    def __init__(self, input_dim: int = 34, hidden_dim: int = 256, 
                 num_classes: int = 4, num_layers: int = 3, dropout: float = 0.4):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 双向LSTM
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # 注意力机制
        self.attention = AttentionLayer(hidden_dim * 2)
        
        # 分类头
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        context = self.attention(lstm_out)
        return self.fc(context)


def train_model(
    data_dir: str,
    output_path: str = "models/lstm_behavior.pth",
    epochs: int = 100,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    hidden_dim: int = 256,
    num_layers: int = 3
):
    """训练改进的行为识别模型"""
    
    logger.info("="*50)
    logger.info("Starting improved model training...")
    logger.info("="*50)
    
    # 设备选择
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # 加载原始数据集
    base_dataset = BehaviorDataset(data_dir)
    
    # 划分训练集和验证集
    train_size = int(0.8 * len(base_dataset))
    val_size = len(base_dataset) - train_size
    train_base, val_base = torch.utils.data.random_split(base_dataset, [train_size, val_size])
    
    # 创建增强数据集
    train_dataset = AugmentedBehaviorDataset(train_base, augment=True)
    val_dataset = AugmentedBehaviorDataset(val_base, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=0)
    
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # 创建改进模型
    model = ImprovedBehaviorLSTM(
        input_dim=34,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=6  # normal/falling/fighting/running/loitering/climbing
    ).to(device)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=10
    )
    
    # 训练循环
    best_val_acc = 0.0
    best_model_state = None
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (sequences, labels) in enumerate(train_loader):
            sequences = sequences.to(device)
            labels = labels.long().to(device)
            
            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_acc = 100. * train_correct / train_total
        
        # 验证阶段
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for sequences, labels in val_loader:
                sequences = sequences.to(device)
                labels = labels.long().to(device)
                
                outputs = model(sequences)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        
        # 学习率调整
        scheduler.step(val_acc)
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
        
        logger.info(f"Epoch {epoch+1}/{epochs} - "
                   f"Train Loss: {train_loss/len(train_loader):.4f}, "
                   f"Train Acc: {train_acc:.2f}%, "
                   f"Val Acc: {val_acc:.2f}%")
    
    # 保存最佳模型
    logger.info(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    if best_model_state is not None:
        torch.save({
            'epoch': epochs,
            'model_state_dict': best_model_state,
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': best_val_acc,
        }, output_path)
        logger.info(f"Model saved to {output_path}")
    
    return model


class BehaviorDataset(Dataset):
    """行为识别数据集"""
    
    def __init__(self, data_dir: str, sequence_length: int = 30, num_classes: int = 6):
        self.data_dir = data_dir
        self.sequence_length = sequence_length
        self.num_classes = num_classes
        self.samples = []
        self.labels = []
        
        self._load_data()
    
    def _load_data(self):
        """加载训练数据"""
        # 检查是否有真实数据
        data_path = os.path.join(self.data_dir, "sequences.npy")
        label_path = os.path.join(self.data_dir, "labels.npy")
        
        if os.path.exists(data_path) and os.path.exists(label_path):
            logger.info(f"Loading data from {self.data_dir}")
            self.samples = np.load(data_path)
            self.labels = np.load(label_path)
            logger.info(f"Loaded {len(self.samples)} samples")
        else:
            # 使用模拟数据
            logger.info("Using simulated training data")
            self._generate_simulated_data()
    
    def _generate_simulated_data(self):
        """生成模拟数据 - 6类动作: normal/falling/fighting/running/loitering/climbing"""
        SL = self.sequence_length
        
        # --- 0: Normal 稳定站立/缓慢移动 ---
        for _ in range(300):
            base = np.random.randn(34) * 0.1
            sequence = np.tile(base, (SL, 1))
            sequence += np.random.randn(SL, 34) * 0.05
            # 缓慢漂移
            drift = np.cumsum(np.random.randn(SL, 34) * 0.005, axis=0)
            sequence += drift
            self.samples.append(sequence.astype(np.float32))
            self.labels.append(0)
        
        # --- 1: Falling 快速下降 ---
        for _ in range(250):
            base = np.random.randn(34) * 0.1
            trend = np.linspace(0, -0.5, SL)
            sequence = np.tile(base, (SL, 1))
            sequence += trend[:, np.newaxis]
            sequence += np.random.randn(SL, 34) * 0.05
            self.samples.append(sequence.astype(np.float32))
            self.labels.append(1)
        
        # --- 2: Fighting 快速不规则运动 ---
        for _ in range(250):
            base = np.random.randn(34) * 0.1
            sequence = np.tile(base, (SL, 1))
            for i in range(SL):
                if i % 3 == 0:
                    sequence[i] += np.random.randn(34) * 0.5
            sequence += np.random.randn(SL, 34) * 0.05
            self.samples.append(sequence.astype(np.float32))
            self.labels.append(2)
        
        # --- 3: Running 周期性大幅运动 ---
        for _ in range(250):
            base = np.random.randn(34) * 0.1
            sequence = np.tile(base, (SL, 1))
            for i in range(SL):
                sequence[i] += np.sin(i * 0.5) * 0.3
            sequence += np.random.randn(SL, 34) * 0.05
            self.samples.append(sequence.astype(np.float32))
            self.labels.append(3)
        
        # --- 4: Loitering 徘徊（来回走动，周期性方向变化）---
        for _ in range(300):
            base = np.random.randn(34) * 0.1
            sequence = np.tile(base, (SL, 1))
            # 关键特征：周期性左右移动（模拟来回走动）
            for i in range(SL):
                # 低频正弦波模拟来回走动
                sequence[i, 0::2] += np.sin(i * 0.3) * 0.15  # x方向来回
                sequence[i, 1::2] += np.sin(i * 0.15) * 0.05  # y方向微小变化
            # 整体位移很小（起点和终点接近）
            sequence += np.random.randn(SL, 34) * 0.04
            self.samples.append(sequence.astype(np.float32))
            self.labels.append(4)
        
        # --- 5: Climbing 攀爬（持续向上，身体倾斜）---
        for _ in range(300):
            base = np.random.randn(34) * 0.1
            sequence = np.tile(base, (SL, 1))
            # 关键特征：y坐标持续下降（向上），身体倾斜
            trend_y = np.linspace(0, -0.4, SL)  # 持续上升
            for i in range(SL):
                sequence[i, 1::2] += trend_y[i]  # y方向持续变化
                # 上半身和下半身有水平偏移（身体倾斜）
                sequence[i, 0:10:2] += 0.1 * np.sin(i * 0.2)  # 上身晃动
                sequence[i, 20:34:2] -= 0.05  # 腿部固定
            sequence += np.random.randn(SL, 34) * 0.04
            self.samples.append(sequence.astype(np.float32))
            self.labels.append(5)
        
        self.samples = np.array(self.samples)
        self.labels = np.array(self.labels)
        
        logger.info(f"Generated {len(self.samples)} simulated samples for {self.num_classes} classes")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.samples[idx]), self.labels[idx]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='训练改进的行为识别模型')
    parser.add_argument('-d', '--data', default='data/behavior', help='训练数据目录')
    parser.add_argument('-o', '--output', default='models/lstm_behavior.pth', help='输出模型路径')
    parser.add_argument('-e', '--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('-b', '--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('-lr', '--learning_rate', type=float, default=0.001, help='学习率')
    parser.add_argument('--hidden_dim', type=int, default=256, help='隐藏层维度')
    parser.add_argument('--num_layers', type=int, default=3, help='LSTM层数')
    args = parser.parse_args()
    
    train_model(
        data_dir=args.data,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers
    )

# -*- coding: utf-8 -*-
"""
行为识别模型训练脚本
使用PyTorch训练LSTM行为识别模型
"""

import os
import sys
import argparse
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BehaviorDataset(Dataset):
    """行为识别数据集"""
    
    def __init__(self, data_dir: str, sequence_length: int = 30):
        self.data_dir = data_dir
        self.sequence_length = sequence_length
        self.samples = []
        self.labels = []
        
        # 加载数据
        self._load_data()
    
    def _load_data(self):
        """加载训练数据"""
        # 简化实现 - 实际需要从标注数据加载
        logger.info(f"Loading data from {self.data_dir}")
        
        # 模拟数据
        num_samples = 1000
        for i in range(num_samples):
            # 生成随机序列数据 (17个关键点 * 2坐标 = 34维)
            sequence = np.random.randn(self.sequence_length, 34).astype(np.float32)
            label = np.random.randint(0, 4)  # 4种行为
            
            self.samples.append(sequence)
            self.labels.append(label)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.samples[idx]), self.labels[idx]


class BehaviorLSTM(nn.Module):
    """LSTM行为识别模型"""
    
    def __init__(self, input_dim: int = 34, hidden_dim: int = 128, 
                 num_layers: int = 2, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        lstm_out, (h_n, c_n) = self.lstm(x)
        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]
        return self.fc(last_output)


def train_model(
    data_dir: str,
    output_path: str = "models/lstm_behavior.pth",
    epochs: int = 50,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    hidden_dim: int = 128,
    num_layers: int = 2
):
    """训练行为识别模型"""
    
    logger.info("Starting training...")
    
    # 设备选择
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # 创建数据集
    dataset = BehaviorDataset(data_dir)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # 创建模型
    model = BehaviorLSTM(
        input_dim=34,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=4
    ).to(device)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # 训练循环
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for sequences, labels in train_loader:
            sequences = sequences.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_acc = train_correct / train_total
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for sequences, labels in val_loader:
                sequences = sequences.to(device)
                labels = labels.to(device)
                
                outputs = model(sequences)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = val_correct / val_total
        
        scheduler.step()
        
        logger.info(f"Epoch {epoch+1}/{epochs} - "
                   f"Train Loss: {train_loss/len(train_loader):.4f}, "
                   f"Train Acc: {train_acc:.4f}, "
                   f"Val Loss: {val_loss/len(val_loader):.4f}, "
                   f"Val Acc: {val_acc:.4f}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
            }, output_path)
            logger.info(f"Best model saved: {output_path}")
    
    logger.info(f"Training completed. Best validation accuracy: {best_val_acc:.4f}")


def export_to_onnx(model_path: str, output_path: str):
    """导出为ONNX格式"""
    import onnx
    
    # 加载模型
    checkpoint = torch.load(model_path, map_location='cpu')
    model = BehaviorLSTM(input_dim=34, hidden_dim=128, num_layers=2, num_classes=4)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 创建示例输入
    dummy_input = torch.randn(1, 30, 34)
    
    # 导出
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=12,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    
    logger.info(f"ONNX model exported: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Train Behavior Recognition Model')
    parser.add_argument('-d', '--data', default='data/datasets/behaviors', help='Data directory')
    parser.add_argument('-o', '--output', default='models/lstm_behavior.pth', help='Output model path')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=2, help='Number of LSTM layers')
    parser.add_argument('--export_onnx', action='store_true', help='Export to ONNX')
    args = parser.parse_args()
    
    train_model(
        data_dir=args.data,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers
    )
    
    if args.export_onnx:
        onnx_path = args.output.replace('.pth', '.onnx')
        export_to_onnx(args.output, onnx_path)


if __name__ == '__main__':
    main()

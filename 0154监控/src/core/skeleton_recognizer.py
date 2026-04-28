# -*- coding: utf-8 -*-
"""
改进的骨架行为识别器
使用增强的LSTM模型 + 注意力机制
"""

import os
import numpy as np
import logging
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class SkeletonActionRecognizer:
    """
    骨架行为识别器
    使用改进的LSTM模型进行行为识别
    """
    
    # 6类动作标签（与训练数据一致）
    ACTION_LABELS = {
        0: 'normal',
        1: 'falling',
        2: 'fighting',
        3: 'running',
        4: 'loitering',
        5: 'climbing'
    }
    
    # 监控场景相关的可疑行为
    SUSPICIOUS_BEHAVIORS = {
        'falling': [1],       # 摔倒
        'fighting': [2],      # 斗殴
        'running': [3],       # 奔跑
        'loitering': [4],     # 徘徊
        'climbing': [5],      # 攀爬
        'abnormal': [1, 2, 3, 4, 5]  # 任何异常行为
    }

    def __init__(
        self,
        model_path: str = "models/lstm_behavior.pth",
        device: str = "cpu",
        num_classes: int = 6
    ):
        self.model_path = model_path
        self.device = device
        self.num_classes = num_classes
        self.model = None
        self.labels = self.ACTION_LABELS
        
        self._load_model()

    def _load_model(self):
        """加载已训练的行为识别模型"""
        logger.info("初始化骨架行为识别模型...")
        
        # 创建与训练脚本相同的改进模型结构
        from scripts.train_improved import ImprovedBehaviorLSTM
        self.model = ImprovedBehaviorLSTM(
            input_dim=34,
            hidden_dim=256,
            num_classes=6,
            num_layers=3,
            dropout=0.4
        )
        
        # 尝试加载预训练权重
        if os.path.exists(self.model_path):
            try:
                logger.info(f"加载预训练模型: {self.model_path}")
                checkpoint = torch.load(self.model_path, map_location='cpu', weights_only=False)
                
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    # 尝试加载，忽略不匹配的键
                    try:
                        self.model.load_state_dict(checkpoint['model_state_dict'])
                        logger.info(f"✓ 预训练模型加载成功! (epoch: {checkpoint.get('epoch', '?')})")
                    except:
                        logger.warning("模型结构不匹配，使用改进的随机初始化模型")
                else:
                    logger.warning("模型文件格式不正确，使用改进的随机初始化模型")
                    
            except Exception as e:
                logger.warning(f"加载预训练模型失败: {e}")
                logger.info("使用改进的随机初始化模型")
        else:
            logger.warning(f"模型文件不存在: {self.model_path}，使用改进的随机初始化模型")
        
        self.model.to(self.device)
        self.model.eval()
        logger.info("✓ 改进的骨架行为识别模型就绪")

    def preprocess_keypoints(self, keypoints: List[np.ndarray]) -> torch.Tensor:
        """预处理关键点数据 - 带数据增强"""
        if not keypoints:
            return torch.zeros(1, 30, 34)
        
        # 取最后30帧
        if len(keypoints) > 30:
            keypoints = keypoints[-30:]
        
        # 转换为numpy数组
        keypoints_array = np.array(keypoints)
        T, num_joints = keypoints_array.shape[:2]
        
        # 填充到30帧
        if T < 30:
            pad_length = 30 - T
            if len(keypoints_array.shape) == 3:
                padding = np.zeros((pad_length, num_joints, keypoints_array.shape[2]))
            else:
                padding = np.zeros((pad_length, num_joints))
            keypoints_array = np.concatenate([keypoints_array, padding], axis=0)
        
        # 只取x,y坐标
        if keypoints_array.shape[2] >= 2:
            keypoints_array = keypoints_array[:, :, :2]
        
        # 填充到17个关节
        if num_joints < 17:
            pad_size = 17 - num_joints
            padding = np.zeros((30, pad_size, 2))
            keypoints_array = np.concatenate([keypoints_array, padding], axis=1)
        
        # 数据增强（推理时不使用）
        # keypoints_array = self._augment_data(keypoints_array)
        
        # 归一化（相对于躯干中心）
        keypoints_array = self._normalize_skeleton(keypoints_array)
        
        # 展平为34维特征
        features = []
        for frame in keypoints_array:
            frame_flat = frame.flatten()
            features.append(frame_flat)
        
        features = np.array(features)
        return torch.from_numpy(features).float().unsqueeze(0)
    
    def _normalize_skeleton(self, skeleton):
        """归一化骨架（相对于躯干中心）"""
        # 躯干中心：肩膀中点 (索引11, 12)
        if skeleton.shape[1] >= 13:
            shoulder_center = (skeleton[:, 11:12, :] + skeleton[:, 12:13, :]) / 2
            skeleton = skeleton - shoulder_center
        
        # 缩放到[-1, 1]
        max_val = np.max(np.abs(skeleton)) + 1e-8
        skeleton = skeleton / max_val
        
        return skeleton

    def _augment_data(self, data):
        """数据增强（训练时使用）"""
        # 随机噪声
        if np.random.random() < 0.3:
            noise = np.random.normal(0, 0.02, data.shape)
            data = data + noise
        
        # 随机时间扭曲
        if np.random.random() < 0.3:
            t = np.linspace(0, 1, data.shape[0])
            warp = np.random.uniform(0.8, 1.2)
            t_warp = t ** warp
            indices = np.linspace(0, len(t) - 1, len(t)).astype(int)
            data = data[indices]
        
        return data

    def recognize(self, keypoints_sequence: List[np.ndarray], top_k: int = 3) -> List[Tuple[str, float]]:
        """识别行为动作"""
        if self.model is None:
            return [("unknown", 0.0)]
        
        try:
            data = self.preprocess_keypoints(keypoints_sequence)
            
            if self.device == "cuda" and torch.cuda.is_available():
                data = data.cuda()
                self.model = self.model.cuda()
            
            with torch.no_grad():
                output = self.model(data)
                probs = torch.softmax(output, dim=1)[0]
            
            topk_probs, topk_indices = torch.topk(probs, min(top_k, self.num_classes))
            
            results = []
            for prob, idx in zip(topk_probs, topk_indices):
                action_name = self.labels.get(idx.item(), f"action_{idx.item()}")
                results.append((action_name, prob.item()))
            
            return results
        
        except Exception as e:
            logger.error(f"行为识别失败: {e}")
            import traceback
            traceback.print_exc()
            return [("error", 0.0)]

    def detect_suspicious_behavior(self, keypoints_sequence: List[np.ndarray]) -> Dict[str, float]:
        """检测可疑行为"""
        results = self.recognize(keypoints_sequence, top_k=4)
        
        suspicious_scores = {behavior: 0.0 for behavior in self.SUSPICIOUS_BEHAVIORS}
        
        for action_name, confidence in results:
            for behavior, action_indices in self.SUSPICIOUS_BEHAVIORS.items():
                if action_indices == [1, 2, 3]:
                    if action_name != 'normal':
                        suspicious_scores[behavior] = max(suspicious_scores[behavior], confidence)
                elif action_name in [self.labels.get(i, '') for i in action_indices]:
                    suspicious_scores[behavior] = max(suspicious_scores[behavior], confidence)
        
        return suspicious_scores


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
        # lstm_output: (batch, seq_len, hidden_dim)
        attn_weights = self.attention(lstm_output)  # (batch, seq_len, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        context = torch.sum(attn_weights * lstm_output, dim=1)  # (batch, hidden_dim)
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
            dropout=dropout,
            bidirectional=True
        )
        
        # 注意力机制
        self.attention = AttentionLayer(hidden_dim * 2)  # *2 for bidirectional
        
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
        # x: (batch, seq_len, input_dim)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim*2)
        
        # 注意力
        context = self.attention(lstm_out)  # (batch, hidden_dim*2)
        
        # 分类
        return self.fc(context)


def create_skeleton_recognizer(model_path: str = "models/lstm_behavior.pth", device: str = "cuda"):
    return SkeletonActionRecognizer(model_path=model_path, device=device)

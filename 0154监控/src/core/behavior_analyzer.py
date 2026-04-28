# -*- coding: utf-8 -*-
"""
行为分析模块
基于YOLOv8目标检测 + LSTM时序网络实现可疑行为识别
"""

import os
import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from collections import deque
import logging
import time

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

try:
    from .skeleton_recognizer import SkeletonActionRecognizer
    HAS_SKELETON = True
except Exception:
    HAS_SKELETON = False

logger = logging.getLogger(__name__)


class BehaviorAnalyzer:
    """行为分析器 - 支持攀爬、徘徊、遗留物品等可疑行为检测"""
    
    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        pose_model_path: str = "models/yolov8n-pose.pt",
        use_skeleton_recognition: bool = False,
        skeleton_model_path: str = "models/weights/agcn-joint.pth",
        skeleton_device: str = "cpu",
        skeleton_alert_threshold: float = 0.6,
        device: str = "cuda",
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        sequence_length: int = 30,
        loitering_threshold: int = 60,
        climbing_threshold: float = 0.7,
        abandoned_timeout: int = 300
    ):
        """
        初始化行为分析器
        
        Args:
            model_path: YOLOv8模型路径
            device: 计算设备
            conf_threshold: 置信度阈值
            iou_threshold: IOU阈值
            sequence_length: 时序序列长度
            loitering_threshold: 徘徊阈值(秒)
            climbing_threshold: 攀爬阈值
            abandoned_timeout: 遗留物品超时(秒)
        """
        self.model_path = model_path
        self.pose_model_path = pose_model_path
        self.use_skeleton_recognition = use_skeleton_recognition
        self.skeleton_model_path = skeleton_model_path
        self.skeleton_device = skeleton_device
        self.skeleton_alert_threshold = skeleton_alert_threshold
        self.device = device
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.sequence_length = sequence_length
        self.loitering_threshold = loitering_threshold
        self.climbing_threshold = climbing_threshold
        self.abandoned_timeout = abandoned_timeout
        
        # 人员轨迹跟踪
        self.person_tracks: Dict[str, deque] = {}
        self.track_id_counter = 0
        
        # 遗留物品检测
        self.stationary_objects: Dict[Tuple[int, int], Dict] = {}
        
        # 区域配置
        self.roi_mask: Optional[np.ndarray] = None
        
        # 加载模型
        self._load_models()
        
        logger.info(f"BehaviorAnalyzer initialized on {device}")
    
    def _load_models(self):
        """加载检测模型"""
        if HAS_YOLO:
            try:
                # CPU-only torch 环境下，避免强制使用 CUDA
                if self.device == "cuda" and HAS_TORCH and (not torch.cuda.is_available()):
                    logger.warning("CUDA not available, falling back to CPU for YOLO")
                    self.device = "cpu"

                self.model = YOLO(self.model_path)
                logger.info(f"Loaded YOLO model from {self.model_path}")
            except Exception as e:
                logger.error(f"Failed to load YOLO model: {e}")
                self.model = None
        else:
            logger.warning("YOLO not available")
            self.model = None

        # 姿态关键点模型（可选）
        self.pose_model = None
        if self.use_skeleton_recognition and HAS_YOLO:
            try:
                self.pose_model = YOLO(self.pose_model_path)
                logger.info(f"Loaded YOLO pose model from {self.pose_model_path}")
            except Exception as e:
                logger.warning(f"Failed to load YOLO pose model: {e}")
                self.pose_model = None

        # 骨架行为识别器（可选）
        self.skeleton_recognizer = None
        if self.use_skeleton_recognition and HAS_SKELETON:
            try:
                self.skeleton_recognizer = SkeletonActionRecognizer(
                    model_path=self.skeleton_model_path,
                    device=self.skeleton_device,
                )
                logger.info(f"Skeleton recognizer enabled: {self.skeleton_model_path}")
            except Exception as e:
                logger.warning(f"Failed to init skeleton recognizer: {e}")
                self.skeleton_recognizer = None
    
    def set_roi(self, roi_points: List[List[int]]):
        """
        设置监控区域(ROI)
        
        Args:
            roi_points: 区域顶点列表 [[x1,y1], [x2,y2], ...]
        """
        # 创建ROI掩码
        mask = np.zeros((1080, 1920), dtype=np.uint8)
        pts = np.array(roi_points, np.int32)
        cv2.fillPoly(mask, [pts], 255)
        self.roi_mask = mask
        logger.info(f"ROI set with {len(roi_points)} points")
    
    def detect_objects(self, image: np.ndarray) -> List[Dict]:
        """
        检测图像中的目标
        
        Args:
            image: BGR格式的图像
            
        Returns:
            检测结果列表
        """
        if self.model is None:
            return []
        
        results = self.model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=[0],  # 只检测人
            device=self.device,
            verbose=False
        )
        
        detections = []
        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None:
                boxes = result.boxes.cpu().numpy()
                for i, box in enumerate(boxes):
                    detections.append({
                        'bbox': box.xyxy[0].astype(int).tolist(),
                        'confidence': float(box.conf[0]),
                        'class_id': int(box.cls[0]),
                        'class_name': result.names[int(box.cls[0])]
                    })
        
        return detections

    def detect_person_pose(self, image: np.ndarray) -> List[Dict]:
        """使用姿态模型检测人员并返回关键点"""
        if self.pose_model is None:
            return []

        results = self.pose_model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=[0],  # person
            device=self.device,
            verbose=False
        )

        detections = []
        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None:
                boxes = result.boxes.cpu().numpy()

                # keypoints: (n, 17, 3)  (x,y,conf)
                kps = None
                try:
                    if getattr(result, "keypoints", None) is not None and result.keypoints.data is not None:
                        kps = result.keypoints.data.cpu().numpy()
                except Exception:
                    kps = None

                for i, box in enumerate(boxes):
                    kp_i = None
                    if kps is not None and i < len(kps):
                        kp_i = kps[i][:, :3].astype(np.float32)  # (17,3)

                    detections.append({
                        'bbox': box.xyxy[0].astype(int).tolist(),
                        'confidence': float(box.conf[0]),
                        'class_id': int(box.cls[0]),
                        'class_name': result.names[int(box.cls[0])],
                        'keypoints': kp_i
                    })

        return detections
    
    def track_person(
        self,
        detections: List[Dict],
        frame_time: float
    ) -> List[Dict]:
        """
        跟踪人员轨迹
        
        Args:
            detections: 检测结果列表
            frame_time: 帧时间戳
            
        Returns:
            带跟踪ID的检测结果
        """
        tracked = []
        
        for det in detections:
            bbox = det['bbox']
            center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
            
            # 简单匹配：找到最近的轨迹
            min_dist = float('inf')
            matched_id = None
            
            for track_id, track in self.person_tracks.items():
                if track:
                    last_pos = track[-1]['center']
                    dist = np.sqrt((center[0] - last_pos[0])**2 + (center[1] - last_pos[1])**2)
                    if dist < min_dist and dist < 100:  # 距离阈值
                        min_dist = dist
                        matched_id = track_id
            
            # 新建轨迹或更新轨迹
            if matched_id is None:
                matched_id = self.track_id_counter
                self.track_id_counter += 1
                self.person_tracks[matched_id] = deque(maxlen=self.sequence_length)
            
            # 更新轨迹
            track_data = {
                'center': center,
                'bbox': bbox,
                'time': frame_time,
                'detection': det,
                'keypoints': det.get('keypoints')
            }
            self.person_tracks[matched_id].append(track_data)
            
            det['track_id'] = matched_id
            det['track'] = list(self.person_tracks[matched_id])
            tracked.append(det)
        
        # 清理过期轨迹
        current_time = time.time()
        expired_ids = []
        for track_id, track in self.person_tracks.items():
            if track and current_time - track[-1]['time'] > 10:  # 10秒无更新
                expired_ids.append(track_id)
        
        for track_id in expired_ids:
            del self.person_tracks[track_id]
        
        return tracked
    
    def detect_loitering(self, person_id: str) -> Tuple[bool, float]:
        """
        检测徘徊行为 — 区分静止/行走/徘徊
        
        核心逻辑：
        - 静止：累计路径短 + 位移短
        - 行走：累计路径长 + 位移长（方向一致）
        - 徘徊：累计路径长 + 位移短（来回走动，方向反复变化）
        
        Args:
            person_id: 人员跟踪ID
            
        Returns:
            (是否徘徊, 徘徊时长)
        """
        if person_id not in self.person_tracks:
            return False, 0.0
        
        track = self.person_tracks[person_id]
        if len(track) < 10:
            return False, 0.0
        
        # 计算轨迹总长度（累计路径）
        total_distance = 0.0
        for i in range(1, len(track)):
            p1 = track[i-1]['center']
            p2 = track[i]['center']
            total_distance += np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)
        
        # 计算位移（起点到终点的直线距离）
        start = track[0]['center']
        end = track[-1]['center']
        displacement = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
        
        # 计算时间跨度
        time_span = track[-1]['time'] - track[0]['time']
        
        if time_span <= 0:
            return False, 0.0
        
        # 路径长度 / 位移比值 — 徘徊时路径长但位移小，比值大
        path_ratio = total_distance / max(displacement, 1.0)
        
        # 方向变化次数：相邻两段运动方向夹角 > 90° 视为折返
        direction_changes = 0
        for i in range(2, len(track)):
            p0 = np.array(track[i-2]['center'])
            p1 = np.array(track[i-1]['center'])
            p2 = np.array(track[i]['center'])
            v1 = p1 - p0
            v2 = p2 - p1
            if np.linalg.norm(v1) > 3 and np.linalg.norm(v2) > 3:
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
                if cos_angle < 0:  # 夹角 > 90°，说明折返
                    direction_changes += 1
        
        speed = total_distance / time_span
        
        # 徘徊判定：有足够移动（不是静止），但位移小，方向反复变化
        is_moving = total_distance > 50  # 至少有一定移动距离
        is_not_going_far = displacement < 150  # 没有走远
        has_back_and_forth = direction_changes >= 2  # 有折返
        stayed_long = time_span > self.loitering_threshold
        
        if is_moving and is_not_going_far and (has_back_and_forth or path_ratio > 2.0) and stayed_long:
            return True, time_span
        
        return False, 0.0
    
    def detect_climbing(self, person_id: str) -> Tuple[bool, float]:
        """
        检测攀爬行为 — 结合轨迹+bbox高宽比+骨架姿态
        
        攀爬特征：
        1. 垂直方向持续上升（y值减小）
        2. bbox高宽比变大（人变"瘦长"）
        3. 骨架：头部/手部高于肩膀，身体倾斜
        4. 整体向上位移明显
        
        Args:
            person_id: 人员跟踪ID
            
        Returns:
            (是否攀爬, 置信度)
        """
        if person_id not in self.person_tracks:
            return False, 0.0
        
        track = self.person_tracks[person_id]
        if len(track) < 8:
            return False, 0.0
        
        recent = list(track)[-8:]
        confidence = 0.0
        
        # --- 信号1：垂直方向持续上升（y值持续减小 = 向上移动）---
        upward_count = 0
        vertical_movement = 0
        horizontal_movement = 0
        for i in range(1, len(recent)):
            p1 = recent[i-1]['center']
            p2 = recent[i]['center']
            dy = p2[1] - p1[1]  # y轴向下为正，dy<0表示上升
            dx = p2[0] - p1[0]
            vertical_movement += abs(dy)
            horizontal_movement += abs(dx)
            if dy < -3:  # 明显向上
                upward_count += 1
        
        if upward_count >= 3:
            confidence += 0.3
        
        # --- 信号2：整体向上位移 ---
        total_dy = recent[-1]['center'][1] - recent[0]['center'][1]
        if total_dy < -30:  # 整体向上移动30像素以上
            confidence += 0.25
        
        # --- 信号3：bbox高宽比变大（攀爬时人变"瘦长"）---
        aspect_ratios = []
        for t in recent:
            bbox = t['bbox']
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            if w > 0:
                aspect_ratios.append(h / w)
        
        if aspect_ratios:
            avg_ratio = np.mean(aspect_ratios)
            # 正常站立高宽比约2-3，攀爬时>3.5
            if avg_ratio > 3.5:
                confidence += 0.2
        
        # --- 信号4：骨架姿态判断（如果有关键点）---
        if recent[-1].get('keypoints') is not None:
            kp = recent[-1]['keypoints']  # (17, 3)
            if kp is not None and len(kp) >= 13:
                try:
                    nose = kp[0][:2]
                    l_shoulder = kp[5][:2]
                    r_shoulder = kp[6][:2]
                    l_hip = kp[11][:2]
                    r_hip = kp[12][:2]
                    
                    # 肩膀中点和髋部中点
                    shoulder_center = (l_shoulder + r_shoulder) / 2
                    hip_center = (l_hip + r_hip) / 2
                    
                    # 身体倾斜度：肩膀和髋部的水平偏移
                    body_lean = abs(shoulder_center[0] - hip_center[0])
                    body_height = abs(shoulder_center[1] - hip_center[1])
                    
                    if body_height > 0:
                        lean_ratio = body_lean / body_height
                        if lean_ratio > 0.5:  # 身体明显倾斜
                            confidence += 0.25
                except Exception:
                    pass
        
        # --- 信号5：垂直运动为主 ---
        if vertical_movement > 40 and vertical_movement > horizontal_movement * 1.5:
            confidence += 0.15
        
        # 阈值判断
        if confidence >= self.climbing_threshold:
            return True, min(1.0, confidence)
        
        return False, 0.0
    
    def detect_abandoned_object(
        self,
        image: np.ndarray,
        frame_time: float
    ) -> List[Dict]:
        """
        检测遗留物品
        
        Args:
            image: 当前帧
            frame_time: 帧时间戳
            
        Returns:
            遗留物品列表
        """
        # 简化的遗留物品检测
        # 实际应用中需要背景建模和前景分割
        
        detections = self.detect_objects(image)
        
        abandoned = []
        
        # 检测静止物体(非人的大物体)
        for det in detections:
            if det['class_name'] != 'person':
                bbox = det['bbox']
                center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
                
                # 检查是否在静止物体列表中
                if center not in self.stationary_objects:
                    self.stationary_objects[center] = {
                        'first_seen': frame_time,
                        'bbox': bbox,
                        'class_name': det['class_name']
                    }
                else:
                    # 检查是否超时
                    stationary = self.stationary_objects[center]
                    duration = frame_time - stationary['first_seen']
                    
                    if duration > self.abandoned_timeout:
                        abandoned.append({
                            'bbox': bbox,
                            'duration': duration,
                            'class_name': det['class_name'],
                            'confidence': det['confidence']
                        })
        
        # 清理过期的静止物体记录
        current_time = frame_time
        expired = [k for k, v in self.stationary_objects.items() 
                   if current_time - v['first_seen'] > self.abandoned_timeout * 2]
        for k in expired:
            del self.stationary_objects[k]
        
        return abandoned
    
    def analyze_frame(
        self,
        image: np.ndarray,
        frame_time: Optional[float] = None
    ) -> Dict:
        """
        分析单帧图像
        
        Args:
            image: 输入图像
            frame_time: 帧时间戳
            
        Returns:
            分析结果
        """
        if frame_time is None:
            frame_time = time.time()
        
        # 目标检测 / 姿态检测（如果启用骨架识别优先用pose，避免重复推理）
        if self.use_skeleton_recognition and self.pose_model is not None:
            detections = self.detect_person_pose(image)
        else:
            detections = self.detect_objects(image)
        
        # 人员跟踪
        tracked = self.track_person(detections, frame_time)
        
        # 行为分析结果
        results = {
            'timestamp': frame_time,
            'detections': tracked,
            'alerts': []
        }
        
        # 检测各种可疑行为
        for person in tracked:
            track_id = person['track_id']
            
            # 徘徊检测
            is_loitering, loitering_time = self.detect_loitering(track_id)
            if is_loitering:
                results['alerts'].append({
                    'type': 'loitering',
                    'track_id': track_id,
                    'confidence': min(1.0, loitering_time / 120),
                    'duration': loitering_time,
                    'bbox': person['bbox']
                })
            
            # 攀爬检测
            is_climbing, climbing_conf = self.detect_climbing(track_id)
            if is_climbing:
                results['alerts'].append({
                    'type': 'climbing',
                    'track_id': track_id,
                    'confidence': climbing_conf,
                    'bbox': person['bbox']
                })

            # 骨架行为识别（可选）
            if self.use_skeleton_recognition and self.skeleton_recognizer is not None:
                track = person.get('track', [])
                # 取最近 sequence_length 帧关键点
                kp_seq = []
                for t in track[-self.sequence_length:]:
                    kp = t.get('keypoints')
                    if kp is not None:
                        kp_seq.append(kp)

                # 至少有一段关键点序列才推理
                if len(kp_seq) >= max(5, min(10, self.sequence_length // 3)):
                    suspicious = self.skeleton_recognizer.detect_suspicious_behavior(kp_seq)
                    for beh, score in suspicious.items():
                        if score >= self.skeleton_alert_threshold:
                            results['alerts'].append({
                                'type': f'skeleton_{beh}',
                                'track_id': track_id,
                                'confidence': float(score),
                                'bbox': person['bbox']
                            })
        
        # 遗留物品检测
        abandoned = self.detect_abandoned_object(image, frame_time)
        for obj in abandoned:
            results['alerts'].append({
                'type': 'abandoned_object',
                'confidence': obj['confidence'],
                'duration': obj['duration'],
                'bbox': obj['bbox'],
                'class_name': obj['class_name']
            })
        
        return results
    
    def detect_intrusion(
        self,
        image: np.ndarray,
        authorized_positions: List[Tuple[int, int]]
    ) -> List[Dict]:
        """
        检测入侵行为
        
        Args:
            image: 输入图像
            authorized_positions: 授权人员位置列表
            
        Returns:
            入侵检测结果
        """
        detections = self.detect_objects(image)
        
        intrusions = []
        
        for det in detections:
            if det['class_name'] == 'person':
                bbox = det['bbox']
                center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
                
                # 检查是否在授权区域内
                if self.roi_mask is not None:
                    if self.roi_mask[center[1], center[0]] == 0:  # 在ROI外
                        intrusions.append({
                            'type': 'intrusion',
                            'bbox': bbox,
                            'confidence': det['confidence'],
                            'location': center
                        })
        
        return intrusions
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return {
            'active_tracks': len(self.person_tracks),
            'stationary_objects': len(self.stationary_objects)
        }
    
    def reset(self):
        """重置分析器状态"""
        self.person_tracks.clear()
        self.stationary_objects.clear()
        self.track_id_counter = 0


class BehaviorLSTM(nn.Module):
    """LSTM行为识别模型"""
    
    def __init__(self, input_dim: int = 34, hidden_dim: int = 128, num_classes: int = 4):
        """
        初始化LSTM模型
        
        Args:
            input_dim: 输入特征维度 (17个关键点 * 2坐标)
            hidden_dim: 隐藏层维度
            num_classes: 行为类别数
        """
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入序列 (batch, seq_len, input_dim)
            
        Returns:
            分类结果 (batch, num_classes)
        """
        lstm_out, _ = self.lstm(x)
        last_output = lstm_out[:, -1, :]
        return self.fc(last_output)


def create_behavior_analyzer(config: Dict) -> BehaviorAnalyzer:
    """工厂函数：创建行为分析器"""
    return BehaviorAnalyzer(
        model_path=config.get('model_path', 'models/yolov8n.pt'),
        device=config.get('device', 'cuda'),
        conf_threshold=config.get('conf_threshold', 0.5),
        iou_threshold=config.get('iou_threshold', 0.45),
        sequence_length=config.get('sequence_length', 30),
        loitering_threshold=config.get('loitering_threshold', 60),
        climbing_threshold=config.get('climbing_threshold', 0.7),
        abandoned_timeout=config.get('abandoned_timeout', 300)
    )

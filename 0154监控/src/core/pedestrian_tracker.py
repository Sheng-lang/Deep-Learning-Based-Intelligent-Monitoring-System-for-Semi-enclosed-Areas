# -*- coding: utf-8 -*-
"""
行人检测与跟踪模块
对视频中的行人进行检测、跟踪，并标注速度与状态（静止/行走/奔跑/徘徊）
"""

import os
import cv2
import numpy as np
from typing import Callable, Dict, List, Optional, Tuple
from collections import deque
import logging
import time
from pathlib import Path

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

logger = logging.getLogger(__name__)

# 速度阈值 (像素/秒) - 用于区分静止/行走/奔跑
SPEED_STATIONARY = 30   # < 30: 静止
SPEED_WALKING = 120     # 30-120: 行走, >120: 奔跑

# 徘徊检测参数
LOITERING_TIME_THRESHOLD = 8       # 秒 - 观察时间阈值
LOITERING_PATH_RATIO = 2.5         # 路径长度/位移的比值阈值，大于此值判定为来回走动
LOITERING_MIN_PATH_LENGTH = 150    # 像素 - 最小累计路径长度（确保不是完全静止）
LOITERING_DISPLACEMENT_MAX = 150   # 像素 - 最大位移阈值（小范围活动）

# 攀爬检测参数
CLIMBING_OBSERVE_FRAMES = 12       # 观察帧数 - 最近N帧用于判断
CLIMBING_TRUNK_ANGLE_THRESH = 30   # 度 - 躯干倾斜角度阈值（相对垂直方向）
CLIMBING_ASPECT_RATIO_THRESH = 1.1 # bbox宽高比阈值 - 低于此值说明身体横向
CLIMBING_VERTICAL_SPEED_THRESH = 40 # 像素/秒 - 垂直方向最小移动速度
CLIMBING_SUSTAINED_FRAMES = 6      # 持续帧数 - 至少连续N帧触发才判定为攀爬


def get_motion_state(speed_px_per_sec: float, is_loitering: bool = False, is_climbing: bool = False) -> str:
    """根据速度返回运动状态，攀爬和徘徊状态优先级最高"""
    if is_climbing:
        return "攀爬"
    if is_loitering:
        return "徘徊"
    if speed_px_per_sec < SPEED_STATIONARY:
        return "静止"
    elif speed_px_per_sec < SPEED_WALKING:
        return "行走"
    else:
        return "奔跑"


def get_state_color(state: str) -> Tuple[int, int, int]:
    """返回状态对应的BGR颜色"""
    colors = {
        "静止": (128, 128, 128),
        "行走": (0, 255, 0),
        "奔跑": (0, 0, 255),
        "徘徊": (0, 165, 255),   # 橙色用于标注徘徊
        "攀爬": (0, 0, 255),     # 红色用于标注攀爬（与奔跑相同，但框更粗+警告文字）
    }
    return colors.get(state, (255, 255, 255))


class PedestrianTracker:
    """行人跟踪器 - 检测、跟踪、计算速度、标注状态"""

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        pose_model_path: str = "models/yolov8n-pose.pt",
        device: str = "cpu",
        conf_threshold: float = 0.4,
        persist_seconds: float = 2.0,  # 轨迹保留时长，用于平滑速度
    ):
        self.model_path = model_path
        self.pose_model_path = pose_model_path
        self.device = device
        self.conf_threshold = conf_threshold
        self.persist_seconds = persist_seconds

        # track_id -> deque of {center, time}
        self.track_history: Dict[int, deque] = {}
        self.model = None
        
        # 徘徊状态跟踪: track_id -> {first_seen, positions, path_length, is_loitering}
        self.loitering_tracking: Dict[int, Dict] = {}
        # 徘徊计数统计
        self.loitering_count = 0

        # 攀爬状态跟踪: track_id -> {pose_history, climbing_frames, is_climbing, last_alert_time}
        self.climbing_tracking: Dict[int, Dict] = {}
        # 攀爬计数统计
        self.climbing_count = 0

        # 加载目标检测模型
        if HAS_YOLO:
            try:
                self.model = YOLO(model_path)
                logger.info(f"PedestrianTracker: YOLO loaded from {model_path}")
            except Exception as e:
                logger.error(f"Failed to load YOLO: {e}")

        # 加载姿态估计模型（用于攀爬检测）
        self.pose_model = None
        if HAS_YOLO and pose_model_path:
            try:
                import os
                if os.path.exists(pose_model_path):
                    self.pose_model = YOLO(pose_model_path)
                    logger.info(f"PedestrianTracker: Pose model loaded from {pose_model_path}")
                else:
                    logger.warning(f"Pose model not found: {pose_model_path}, climbing detection disabled")
            except Exception as e:
                logger.warning(f"Failed to load pose model: {e}, climbing detection disabled")

    def _draw_chinese_text(self, img: np.ndarray, text: str, pos: Tuple[int, int], color: Tuple[int, int, int], font_size: int = 18):
        """绘制中文文本（使用PIL绘制后叠加到图像）"""
        try:
            from PIL import Image, ImageDraw, ImageFont
            
            h, w = img.shape[:2]
            
            # 尝试加载中文字体
            font_paths = [
                '/System/Library/Fonts/PingFang.ttc',
                '/System/Library/Fonts/STHeiti Light.ttc',
                '/System/Library/Fonts/Hiragino Sans GB.ttc',
                '/System/Library/Fonts Supplemental/Arial Unicode.ttf',
            ]
            font = None
            for fp in font_paths:
                try:
                    font = ImageFont.truetype(fp, font_size)
                    break
                except Exception:
                    continue
            if font is None:
                font = ImageFont.load_default()
            
            # 将OpenCV图像转换为PIL图像
            img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(img_pil)
            
            # 获取文本边界框
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
            
            x, y = pos
            
            # 确保坐标在图像范围内
            x = max(0, min(x, w - text_w - 4))
            y = max(text_h + 4, min(y, h - 4))
            
            # 绘制背景矩形（带黑色边框）
            bg_x1 = x - 3
            bg_y1 = y - text_h - 3
            bg_x2 = x + text_w + 5
            bg_y2 = y + 3
            draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(0, 0, 0))  # 黑色边框
            draw.rectangle([bg_x1 + 1, bg_y1 + 1, bg_x2 - 1, bg_y2 - 1], fill=color)
            
            # 绘制文字（白色）
            draw.text((x + 2, y - text_h - 1), text, font=font, fill=(255, 255, 255))
            
            # 转换回OpenCV图像
            img[:] = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        except Exception as e:
            logger.warning(f"Failed to draw Chinese text: {e}")
            # Fallback: 使用OpenCV绘制
            cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    def _update_history(self, track_id: int, center: Tuple[int, int], t: float):
        """更新轨迹历史"""
        if track_id not in self.track_history:
            self.track_history[track_id] = deque(maxlen=60)  # 约2秒@30fps
        self.track_history[track_id].append({"center": center, "time": t})
        # 清理过旧的点
        while self.track_history[track_id] and t - self.track_history[track_id][0]["time"] > self.persist_seconds:
            self.track_history[track_id].popleft()

    def _compute_speed(self, track_id: int, fps: float) -> float:
        """根据轨迹历史计算速度 (像素/秒)"""
        if track_id not in self.track_history or len(self.track_history[track_id]) < 2:
            return 0.0
        hist = self.track_history[track_id]
        total_dist = 0.0
        for i in range(1, len(hist)):
            p1 = hist[i - 1]["center"]
            p2 = hist[i]["center"]
            total_dist += np.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
        dt = hist[-1]["time"] - hist[0]["time"]
        if dt <= 0:
            return 0.0
        return total_dist / dt

    def _check_loitering(self, track_id: int, center: Tuple[int, int], t: float) -> bool:
        """
        检测徘徊：通过分析轨迹特征判断是否为徘徊行为
        
        徘徊判定条件（满足任一即可）：
        1. 来回走动：累计路径很长但位移很小（路径长度/位移 > 阈值）
        2. 小范围活动：观察时间内移动范围小但有一定活动量
        
        Args:
            track_id: 跟踪ID
            center: 当前中心点坐标
            t: 当前时间戳
            
        Returns:
            是否判定为徘徊
        """
        if track_id not in self.loitering_tracking:
            # 首次见到此人，初始化追踪
            self.loitering_tracking[track_id] = {
                'first_seen': t,
                'start_pos': center,
                'positions': [(center, t)],  # (position, timestamp)
                'path_length': 0.0,
                'is_loitering': False,
                'loitering_started': False
            }
            return False
        
        tracking = self.loitering_tracking[track_id]
        positions = tracking['positions']
        last_pos, last_time = positions[-1]
        
        # 计算与上一帧的位移
        frame_displacement = np.sqrt(
            (center[0] - last_pos[0]) ** 2 + 
            (center[1] - last_pos[1]) ** 2
        )
        
        # 更新累计路径长度
        tracking['path_length'] += frame_displacement
        
        # 记录新位置（保持最近N个位置用于计算方向变化）
        tracking['positions'].append((center, t))
        if len(tracking['positions']) > 150:  # 保留约5秒@30fps的位置
            tracking['positions'].pop(0)
        
        # 计算已观察时间
        observed_time = t - tracking['first_seen']
        start_pos = tracking['start_pos']
        
        # 计算总位移（从起点到现在）
        total_displacement = np.sqrt(
            (center[0] - start_pos[0]) ** 2 + 
            (center[1] - start_pos[1]) ** 2
        )
        
        # ========== 徘徊判定逻辑 ==========
        is_loitering = False
        path_length = tracking['path_length']
        
        if observed_time >= LOITERING_TIME_THRESHOLD:
            
            # 条件1：来回走动检测
            # 累计路径很长，但总位移很小，说明在来回走
            if total_displacement > 0:
                path_ratio = path_length / total_displacement
                if path_ratio >= LOITERING_PATH_RATIO and path_length >= LOITERING_MIN_PATH_LENGTH:
                    is_loitering = True
                    logger.info(f"[徘徊检测] track_id={track_id} 来回走动: 路径={path_length:.0f}px, 位移={total_displacement:.0f}px, 比值={path_ratio:.1f}")
            
            # 条件2：小范围活动检测（位移不大但有足够活动）
            # 当位移较小且累计路径达到一定长度时也判定为徘徊
            if not is_loitering:
                if total_displacement <= LOITERING_DISPLACEMENT_MAX and path_length >= LOITERING_MIN_PATH_LENGTH:
                    is_loitering = True
                    logger.info(f"[徘徊检测] track_id={track_id} 小范围徘徊: 路径={path_length:.0f}px, 位移={total_displacement:.0f}px")
        
        # 更新徘徊状态
        if is_loitering and not tracking['is_loitering']:
            tracking['is_loitering'] = True
            tracking['loitering_started'] = True
            self.loitering_count += 1
            logger.info(f"[徘徊检测] track_id={track_id} 判定为徘徊! 时间={observed_time:.1f}s")
        
        # 如果位移突然变大（走出去了），重置追踪
        if total_displacement > LOITERING_DISPLACEMENT_MAX * 2 and path_length > LOITERING_MIN_PATH_LENGTH * 2:
            if tracking['is_loitering']:
                logger.info(f"[徘徊检测] track_id={track_id} 离开徘徊区域")
            # 重置该ID的追踪数据（保留track_id但清空状态）
            tracking['first_seen'] = t
            tracking['start_pos'] = center
            tracking['positions'] = [(center, t)]
            tracking['path_length'] = 0.0
            tracking['is_loitering'] = False
        
        return tracking.get('is_loitering', False)

    def _check_climbing(
        self,
        track_id: int,
        center: Tuple[int, int],
        bbox: Tuple[int, int, int, int],
        keypoints: Optional[np.ndarray],
        t: float,
    ) -> bool:
        """
        检测攀爬行为：基于骨架关键点分析躯干角度 + bbox宽高比 + 垂直运动

        攀爬判定条件（多特征融合）：
        1. 躯干倾斜角度大（肩膀中点与髋部中点连线偏离垂直方向 > 阈值）
        2. bbox宽高比异常（身体横向，宽接近或大于高）
        3. 垂直方向有持续位移（人在向上或向下移动）
        4. 上述特征持续出现 >= SUSTAINED_FRAMES 帧

        Args:
            track_id: 跟踪ID
            center: 当前中心点坐标 (cx, cy)
            bbox: 边界框 (x1, y1, x2, y2)
            keypoints: YOLOv8-Pose 关键点 (17, 3) — [x, y, conf]，可为None
            t: 当前时间戳

        Returns:
            是否判定为攀爬
        """
        x1, y1, x2, y2 = bbox
        bbox_h = y2 - y1
        bbox_w = x2 - x1

        if track_id not in self.climbing_tracking:
            self.climbing_tracking[track_id] = {
                'pose_history': deque(maxlen=CLIMBING_OBSERVE_FRAMES),
                'climbing_frames': 0,      # 连续判定为攀爬的帧数
                'is_climbing': False,
                'last_alert_time': 0,
                'vertical_positions': deque(maxlen=CLIMBING_OBSERVE_FRAMES),  # (cy, t)
            }

        tracking = self.climbing_tracking[track_id]

        # --- 特征1：躯干倾斜角度 ---
        trunk_angle = 0.0
        has_trunk_angle = False
        if keypoints is not None and len(keypoints) >= 13:
            ls = keypoints[5]   # left shoulder
            rs = keypoints[6]   # right shoulder
            lh = keypoints[11]  # left hip
            rh = keypoints[12]  # right hip
            if (ls[2] > 0.3 and rs[2] > 0.3 and lh[2] > 0.3 and rh[2] > 0.3):
                shoulder_mid = np.array([(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2])
                hip_mid = np.array([(lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2])
                trunk_vec = hip_mid - shoulder_mid
                # 角度：相对于垂直方向（y轴向下），trunk_vec[0]为横向偏移
                trunk_angle = np.degrees(np.arctan2(abs(trunk_vec[0]), abs(trunk_vec[1])))
                has_trunk_angle = True

        # --- 特征2：bbox宽高比 ---
        aspect_ratio = bbox_h / bbox_w if bbox_w > 0 else 999

        # --- 记录位置用于计算垂直速度 ---
        tracking['vertical_positions'].append((center[1], t))  # cy, time

        # --- 特征3：垂直方向速度 ---
        vertical_speed = 0.0
        vpos = tracking['vertical_positions']
        if len(vpos) >= 3:
            # 用最近几帧的线性回归计算垂直速度
            ys = np.array([p[0] for p in vpos])
            ts = np.array([p[1] for p in vpos])
            dt = ts[-1] - ts[0]
            if dt > 0:
                vertical_speed = abs(ys[-1] - ys[0]) / dt  # 像素/秒

        # --- 保存当前帧特征 ---
        tracking['pose_history'].append({
            'trunk_angle': trunk_angle,
            'has_trunk_angle': has_trunk_angle,
            'aspect_ratio': aspect_ratio,
            'vertical_speed': vertical_speed,
        })

        # --- 攀爬判定逻辑 ---
        # 至少需要3帧观察
        if len(tracking['pose_history']) < 3:
            return False

        recent = list(tracking['pose_history'])[-CLIMBING_OBSERVE_FRAMES:]

        # 投票机制：统计最近N帧中满足攀爬特征的帧数
        climbing_score = 0
        for frame_feat in recent:
            score = 0
            # 躯干倾斜角度极大（>45°）→ 强特征，直接+2
            if frame_feat['has_trunk_angle'] and frame_feat['trunk_angle'] > CLIMBING_TRUNK_ANGLE_THRESH + 15:
                score += 2
            # 躯干倾斜角度较大 → 中等特征
            elif frame_feat['has_trunk_angle'] and frame_feat['trunk_angle'] > CLIMBING_TRUNK_ANGLE_THRESH:
                score += 1
            # bbox宽高比异常 → 中等特征（权重1）
            if frame_feat['aspect_ratio'] < CLIMBING_ASPECT_RATIO_THRESH:
                score += 1
            # 垂直方向有持续移动 → 辅助特征（权重1）
            if frame_feat['vertical_speed'] > CLIMBING_VERTICAL_SPEED_THRESH:
                score += 1
            # 得分 >= 2 判定该帧为攀爬帧
            if score >= 2:
                climbing_score += 1

        # 连续攀爬帧 >= 阈值 → 判定为攀爬
        is_climbing = climbing_score >= CLIMBING_SUSTAINED_FRAMES

        # 更新状态
        if is_climbing:
            tracking['climbing_frames'] = climbing_score
            if not tracking['is_climbing']:
                tracking['is_climbing'] = True
                self.climbing_count += 1
                logger.info(
                    f"[攀爬检测] track_id={track_id} 判定为攀爬! "
                    f"躯干角={trunk_angle:.1f}° 宽高比={aspect_ratio:.2f} "
                    f"垂直速度={vertical_speed:.1f}px/s 攀爬帧={climbing_score}/{len(recent)}"
                )
        else:
            # 攀爬帧不足则恢复（需要连续2帧非攀爬才取消，避免抖动）
            if tracking['is_climbing'] and climbing_score <= 1:
                tracking['is_climbing'] = False
                tracking['climbing_frames'] = 0

        return tracking.get('is_climbing', False)

    def process_video(
        self,
        input_path: str,
        output_path: str,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> Dict:
        """
        处理视频：检测行人、跟踪、标注速度与状态，输出带标注的视频

        Args:
            input_path: 输入视频路径
            output_path: 输出视频路径
            progress_callback: 进度回调 (current_frame, total_frames, message)

        Returns:
            {
                'success': bool,
                'total_frames': int,
                'total_pedestrians': int,
                'output_path': str,
                'stats': { '静止': n, '行走': n, '奔跑': n }
            }
        """
        if not self.model:
            return {"success": False, "error": "YOLO model not loaded"}

        logger.info(f"[视频监测] 阶段1: 打开视频 {input_path}")
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            return {"success": False, "error": f"Cannot open video: {input_path}"}

        logger.info(f"[视频监测] 阶段2: 读取视频元信息")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        logger.info(f"[视频监测] 阶段2: 视频信息 {width}x{height}, {fps:.1f}fps, 共 {total_frames} 帧")

        logger.info(f"[视频监测] 阶段3: 创建输出 VideoWriter")
        # 优先尝试 H.264(avc1)，浏览器兼容性更好；失败则用 mp4v
        for codec in ("avc1", "H264", "mp4v"):
            try:
                fourcc = cv2.VideoWriter_fourcc(*(codec if len(codec) == 4 else codec[:4]))
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                if out.isOpened():
                    logger.info(f"[视频监测] 使用编码: {codec}")
                    break
            except Exception:
                pass
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            logger.info("[视频监测] 使用编码: mp4v (fallback)")
        if not out.isOpened():
            cap.release()
            return {"success": False, "error": f"无法创建输出视频: {output_path}"}
        logger.info(f"[视频监测] 阶段3: 输出视频已创建，开始逐帧处理...")

        self.track_history.clear()
        self.loitering_tracking.clear()
        self.loitering_count = 0
        self.climbing_tracking.clear()
        self.climbing_count = 0
        seen_ids = set()
        state_counts = {"静止": 0, "行走": 0, "奔跑": 0, "徘徊": 0, "攀爬": 0}
        frame_idx = 0

        # 如果有pose模型，优先用pose做track（同时获取关键点和跟踪ID）
        use_pose = self.pose_model is not None
        track_model = self.pose_model if use_pose else self.model

        logger.info(f"[视频监测] 阶段4: 开始逐帧 YOLO 推理与写入 (pose={use_pose})")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                t = frame_idx / fps

                # YOLOv8 track - 只检测人 (class 0)
                results = track_model.track(
                    frame,
                    persist=True,
                    conf=self.conf_threshold,
                    iou=0.45,
                    classes=[0],
                    device=self.device,
                    verbose=False,
                )

                if results and len(results) > 0:
                    r = results[0]
                    if r.boxes is not None and r.boxes.id is not None:
                        boxes = r.boxes.xyxy.cpu().numpy()
                        track_ids = r.boxes.id.cpu().numpy().astype(int)

                        # 提取关键点（如果用pose模型）
                        keypoints_data = None
                        if use_pose:
                            try:
                                if r.keypoints is not None and r.keypoints.data is not None:
                                    keypoints_data = r.keypoints.data.cpu().numpy()  # (n, 17, 3)
                            except Exception:
                                keypoints_data = None

                        for i, (box, tid) in enumerate(zip(boxes, track_ids)):
                            x1, y1, x2, y2 = map(int, box)
                            cx = (x1 + x2) // 2
                            cy = (y1 + y2) // 2

                            # 获取当前人物的关键点
                            kp = keypoints_data[i] if (keypoints_data is not None and i < len(keypoints_data)) else None

                            self._update_history(tid, (cx, cy), t)
                            speed = self._compute_speed(tid, fps)
                            is_loitering = self._check_loitering(tid, (cx, cy), t)
                            is_climbing = self._check_climbing(tid, (cx, cy), (x1, y1, x2, y2), kp, t)
                            state = get_motion_state(speed, is_loitering, is_climbing)

                            if tid not in seen_ids:
                                seen_ids.add(tid)
                            state_counts[state] = state_counts.get(state, 0) + 1

                            color = get_state_color(state)

                            # 攀爬状态：绘制更粗的框 + 警告
                            thickness = 4 if state == "攀爬" else 3
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

                            # 标签
                            label = state
                            
                            # 攀爬时附加躯干角度信息
                            if state == "攀爬" and tid in self.climbing_tracking:
                                hist = self.climbing_tracking[tid]['pose_history']
                                if hist:
                                    last_feat = hist[-1]
                                    if last_feat['has_trunk_angle']:
                                        label = f"攀爬 {last_feat['trunk_angle']:.0f}°"

                            # 在框下方绘制状态标签
                            label_y = y2 + 20

                            # 使用draw_chinese_text绘制中文标签
                            try:
                                self._draw_chinese_text(frame, label, (x1, label_y), color)
                            except Exception:
                                cv2.putText(
                                    frame, label,
                                    (x1, label_y),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6, color, 2,
                                    cv2.LINE_AA,
                                )

                out.write(frame)
                frame_idx += 1

                # 每N帧报告进度
                report_interval = 5 if (total_frames and total_frames < 300) else (50 if (total_frames and total_frames < 3000) else 100)
                if report_interval <= 0:
                    report_interval = 50
                if progress_callback and (frame_idx % report_interval == 0 or (total_frames and frame_idx == total_frames) or frame_idx == 1):
                    progress_callback(frame_idx, total_frames or frame_idx, f"已处理 {frame_idx}/{total_frames or '?'} 帧")
                elif not progress_callback and (frame_idx % 50 == 0 or frame_idx == 1):
                    pct = min(100, frame_idx * 100 // (total_frames or frame_idx)) if total_frames else 0
                    logger.info(f"[视频监测] 进度: {frame_idx}/{total_frames or '?'} 帧 ({pct}%) | 检测到 {len(seen_ids)} 人")

        finally:
            cap.release()
            if out:
                out.release()

        logger.info(f"[视频监测] 完成: {frame_idx} 帧, {len(seen_ids)} 人, 徘徊: {self.loitering_count} 次, 攀爬: {self.climbing_count} 次, 输出: {output_path}")
        return {
            "success": True,
            "total_frames": frame_idx,
            "total_pedestrians": len(seen_ids),
            "output_path": output_path,
            "stats": state_counts,
            "loitering_count": self.loitering_count,
            "climbing_count": self.climbing_count,
        }

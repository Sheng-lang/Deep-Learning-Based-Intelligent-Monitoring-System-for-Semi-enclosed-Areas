# -*- coding: utf-8 -*-
"""
视频流处理模块
支持RTSP/WebSocket视频流接入、帧处理、录像存储
"""

import os
import cv2
import numpy as np
import threading
import queue
import time
import logging
from typing import List, Optional, Dict, Callable
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class VideoStream:
    """视频流基类"""
    
    def __init__(self, stream_id: str, source: str):
        self.stream_id = stream_id
        self.source = source
        self.is_active = False
        self.fps = 0
        self.frame_count = 0
    
    def read(self) -> Optional[np.ndarray]:
        """读取下一帧"""
        raise NotImplementedError
    
    def release(self):
        """释放资源"""
        raise NotImplementedError


class RTSPStream(VideoStream):
    """RTSP视频流"""
    
    def __init__(
        self,
        stream_id: str,
        rtsp_url: str,
        buffer_size: int = 3,
        timeout: int = 30
    ):
        super().__init__(stream_id, rtsp_url)
        self.rtsp_url = rtsp_url
        self.buffer_size = buffer_size
        self.timeout = timeout
        self.cap = None
        self.lock = threading.Lock()
    
    def _open(self) -> bool:
        """打开视频流"""
        try:
            self.cap = cv2.VideoCapture(self.rtsp_url)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
            
            # 设置超时
            self.cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.timeout * 1000)
            
            if not self.cap.isOpened():
                logger.error(f"Failed to open RTSP stream: {self.rtsp_url}")
                return False
            
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.is_active = True
            logger.info(f"RTSP stream opened: {self.stream_id}")
            return True
        
        except Exception as e:
            logger.error(f"Error opening RTSP stream: {e}")
            return False
    
    def read(self) -> Optional[np.ndarray]:
        """读取下一帧"""
        if self.cap is None or not self.is_active:
            return None
        
        with self.lock:
            ret, frame = self.cap.read()
            
            if not ret:
                # 尝试重新连接
                self._open()
                return None
            
            self.frame_count += 1
            return frame
    
    def release(self):
        """释放资源"""
        with self.lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.is_active = False
            logger.info(f"RTSP stream released: {self.stream_id}")


class VideoProcessor:
    """视频处理器 - 多路视频流管理"""
    
    def __init__(
        self,
        output_dir: str = "data/videos",
        snapshot_dir: str = "data/snapshots",
        max_concurrent: int = 16,
        frame_skip: int = 1
    ):
        """
        初始化视频处理器
        
        Args:
            output_dir: 视频输出目录
            snapshot_dir: 截图输出目录
            max_concurrent: 最大并发流数
            frame_skip: 跳帧数(用于降低处理频率)
        """
        self.output_dir = output_dir
        self.snapshot_dir = snapshot_dir
        self.max_concurrent = max_concurrent
        self.frame_skip = frame_skip
        
        # 视频流管理
        self.streams: Dict[str, RTSPStream] = {}
        self.stream_lock = threading.Lock()
        
        # 帧队列
        self.frame_queues: Dict[str, queue.Queue] = {}
        
        # 处理回调
        self.processors: Dict[str, Callable] = {}
        
        # 录像器
        self.recorders: Dict[str, Dict] = {}
        
        # 创建目录
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(snapshot_dir, exist_ok=True)
        
        logger.info(f"VideoProcessor initialized: max {max_concurrent} streams")
    
    def add_stream(
        self,
        stream_id: str,
        rtsp_url: str,
        processor: Optional[Callable] = None
    ) -> bool:
        """
        添加视频流
        
        Args:
            stream_id: 流ID
            rtsp_url: RTSP地址
            processor: 帧处理回调函数
            
        Returns:
            是否添加成功
        """
        with self.stream_lock:
            if len(self.streams) >= self.max_concurrent:
                logger.warning(f"Max concurrent streams reached: {self.max_concurrent}")
                return False
            
            if stream_id in self.streams:
                logger.warning(f"Stream already exists: {stream_id}")
                return False
            
            # 创建视频流
            stream = RTSPStream(stream_id, rtsp_url)
            if not stream._open():
                return False
            
            self.streams[stream_id] = stream
            self.frame_queues[stream_id] = queue.Queue(maxsize=10)
            
            if processor:
                self.processors[stream_id] = processor
            
            # 启动读取线程
            thread = threading.Thread(
                target=self._read_loop,
                args=(stream_id,),
                daemon=True
            )
            thread.start()
            
            logger.info(f"Added stream: {stream_id}")
            return True
    
    def remove_stream(self, stream_id: str) -> bool:
        """
        移除视频流
        
        Args:
            stream_id: 流ID
            
        Returns:
            是否移除成功
        """
        with self.stream_lock:
            if stream_id not in self.streams:
                return False
            
            # 停止录像
            if stream_id in self.recorders:
                self.stop_recording(stream_id)
            
            # 释放流
            self.streams[stream_id].release()
            
            del self.streams[stream_id]
            del self.frame_queues[stream_id]
            
            if stream_id in self.processors:
                del self.processors[stream_id]
            
            logger.info(f"Removed stream: {stream_id}")
            return True
    
    def _read_loop(self, stream_id: str):
        """读取视频帧的循环"""
        stream = self.streams.get(stream_id)
        frame_count = 0
        
        while stream and stream.is_active:
            frame = stream.read()
            
            if frame is not None:
                frame_count += 1
                
                # 跳帧处理
                if frame_count % (self.frame_skip + 1) == 0:
                    # 放入队列
                    try:
                        self.frame_queues[stream_id].put_nowait(frame)
                    except queue.Full:
                        pass
                    
                    # 调用处理回调
                    if stream_id in self.processors:
                        try:
                            self.processors[stream_id](frame)
                        except Exception as e:
                            logger.error(f"Processor error for {stream_id}: {e}")
            
            # 控制帧率
            time.sleep(0.01)
    
    def get_frame(self, stream_id: str, timeout: float = 1.0) -> Optional[np.ndarray]:
        """
        获取视频帧
        
        Args:
            stream_id: 流ID
            timeout: 超时时间
            
        Returns:
            视频帧
        """
        if stream_id not in self.frame_queues:
            return None
        
        try:
            return self.frame_queues[stream_id].get(timeout=timeout)
        except queue.Empty:
            return None
    
    def save_snapshot(
        self,
        stream_id: str,
        image: np.ndarray,
        prefix: str = "snapshot"
    ) -> str:
        """
        保存截图
        
        Args:
            stream_id: 流ID
            image: 图像
            prefix: 文件名前缀
            
        Returns:
            保存的文件路径
        """
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"{prefix}_{stream_id}_{timestamp}.jpg"
        filepath = os.path.join(self.snapshot_dir, filename)
        
        cv2.imwrite(filepath, image)
        
        return filepath
    
    def start_recording(
        self,
        stream_id: str,
        duration: int = 60,
        fps: int = 25
    ) -> bool:
        """
        开始录像
        
        Args:
            stream_id: 流ID
            duration: 录像时长(秒)
            fps: 帧率
            
        Returns:
            是否开始成功
        """
        if stream_id not in self.streams:
            return False
        
        if stream_id in self.recorders:
            logger.warning(f"Already recording: {stream_id}")
            return False
        
        # 创建视频写入器
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"recording_{stream_id}_{timestamp}.avi"
        filepath = os.path.join(self.output_dir, filename)
        
        stream = self.streams[stream_id]
        width = int(stream.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(stream.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        writer = cv2.VideoWriter(filepath, fourcc, fps, (width, height))
        
        if not writer.isOpened():
            logger.error(f"Failed to create video writer: {filepath}")
            return False
        
        # 录像信息
        self.recorders[stream_id] = {
            'writer': writer,
            'start_time': time.time(),
            'duration': duration,
            'filepath': filepath,
            'frame_count': 0
        }
        
        # 启动录像线程
        thread = threading.Thread(
            target=self._record_loop,
            args=(stream_id,),
            daemon=True
        )
        thread.start()
        
        logger.info(f"Started recording: {stream_id} -> {filepath}")
        return True
    
    def _record_loop(self, stream_id: str):
        """录像循环"""
        recorder = self.recorders.get(stream_id)
        if recorder is None:
            return
        
        writer = recorder['writer']
        start_time = recorder['start_time']
        duration = recorder['duration']
        
        while stream_id in self.recorders:
            # 检查是否超时
            if time.time() - start_time > duration:
                self.stop_recording(stream_id)
                break
            
            # 获取帧并写入
            frame = self.get_frame(stream_id, timeout=0.5)
            if frame is not None:
                writer.write(frame)
                recorder['frame_count'] += 1
            
            time.sleep(0.04)  # ~25fps
    
    def stop_recording(self, stream_id: str) -> Optional[str]:
        """
        停止录像
        
        Args:
            stream_id: 流ID
            
        Returns:
            录像文件路径
        """
        if stream_id not in self.recorders:
            return None
        
        recorder = self.recorders[stream_id]
        recorder['writer'].release()
        
        filepath = recorder['filepath']
        frame_count = recorder['frame_count']
        
        del self.recorders[stream_id]
        
        logger.info(f"Stopped recording: {stream_id}, {frame_count} frames -> {filepath}")
        return filepath
    
    def get_stream_info(self, stream_id: str) -> Optional[Dict]:
        """获取流信息"""
        if stream_id not in self.streams:
            return None
        
        stream = self.streams[stream_id]
        return {
            'stream_id': stream_id,
            'source': stream.source,
            'is_active': stream.is_active,
            'fps': stream.fps,
            'frame_count': stream.frame_count,
            'is_recording': stream_id in self.recorders
        }
    
    def list_streams(self) -> List[Dict]:
        """列出所有流"""
        return [
            self.get_stream_info(stream_id)
            for stream_id in self.streams.keys()
        ]
    
    def release_all(self):
        """释放所有资源"""
        with self.stream_lock:
            for stream_id in list(self.streams.keys()):
                self.remove_stream(stream_id)
        
        logger.info("VideoProcessor released all resources")


class VideoAnalyzer:
    """视频分析器 - 整合人脸识别、权限检查和行为分析"""
    
    def __init__(
        self,
        face_recognizer,
        behavior_analyzer,
        video_processor: VideoProcessor,
        alert_manager=None,
        camera_config: Dict = None
    ):
        self.face_recognizer = face_recognizer
        self.behavior_analyzer = behavior_analyzer
        self.video_processor = video_processor
        self.alert_manager = alert_manager
        self.camera_config = camera_config or {}
        
        # 区域权限配置
        self.restricted_areas = {}
        if camera_config:
            self._load_area_config()
    
    def _load_area_config(self):
        """加载区域权限配置"""
        for camera_id, config in self.camera_config.items():
            area_id = config.get('area_id', camera_id)
            restricted = config.get('restricted', False)
            required_level = config.get('required_permission_level', 0)
            self.restricted_areas[camera_id] = {
                'area_id': area_id,
                'restricted': restricted,
                'required_level': required_level
            }
    
    def analyze_stream(self, stream_id: str) -> Dict:
        """
        分析视频流（包含人脸识别、权限检查、行为分析）
        
        Args:
            stream_id: 流ID
            
        Returns:
            分析结果
        """
        frame = self.video_processor.get_frame(stream_id)
        if frame is None:
            return {'error': 'No frame available'}
        
        result = {
            'timestamp': time.time(),
            'stream_id': stream_id,
            'frame_shape': frame.shape,
            'faces': [],
            'behaviors': [],
            'alerts': []
        }
        
        # 1. 人脸检测与识别
        face_results = self.face_recognizer.detect_face(frame)
        
        # 2. 对检测到的人脸进行身份验证和权限检查
        recognized_faces = []
        unauthorized_count = 0
        
        for face in face_results:
            face_image = self._extract_face_image(frame, face.get('bbox'))
            
            if face_image is not None:
                # 尝试识别身份
                matches = self.face_recognizer.verify(face_image, top_k=1)
                
                if matches:
                    best_match = matches[0]
                    person_id = best_match.get('person_id')
                    name = best_match.get('name')
                    similarity = best_match.get('similarity', 0)
                    
                    # 检查该区域的权限
                    area_config = self.restricted_areas.get(stream_id, {})
                    if area_config.get('restricted'):
                        permission_result = self.face_recognizer.check_permission(
                            person_id, 
                            area_config.get('area_id', stream_id)
                        )
                        
                        face_info = {
                            'person_id': person_id,
                            'name': name,
                            'similarity': similarity,
                            'authorized': permission_result.get('allowed', False),
                            'permission_reason': permission_result.get('reason', ''),
                            'bbox': face.get('bbox')
                        }
                        
                        # 未授权闯入报警
                        if not permission_result.get('allowed'):
                            unauthorized_count += 1
                            result['alerts'].append({
                                'type': 'unauthorized_access',
                                'person_id': person_id,
                                'name': name,
                                'area_id': area_config.get('area_id', stream_id),
                                'reason': permission_result.get('reason', ''),
                                'confidence': similarity
                            })
                            
                            # 触发报警
                            if self.alert_manager:
                                self.alert_manager.add_alert(
                                    alert_type='unauthorized_access',
                                    zone_id=area_config.get('area_id', stream_id),
                                    camera_id=stream_id,
                                    confidence=similarity,
                                    details={
                                        'person': name,
                                        'reason': permission_result.get('reason', '')
                                    }
                                )
                    else:
                        face_info = {
                            'person_id': person_id,
                            'name': name,
                            'similarity': similarity,
                            'authorized': True,
                            'bbox': face.get('bbox')
                        }
                else:
                    # 未识别到身份（可能是陌生人）
                    face_info = {
                        'person_id': 'unknown',
                        'name': '陌生人',
                        'similarity': 0,
                        'authorized': False,
                        'permission_reason': '未注册',
                        'bbox': face.get('bbox')
                    }
                    
                    # 敏感区域陌生人报警
                    area_config = self.restricted_areas.get(stream_id, {})
                    if area_config.get('restricted'):
                        unauthorized_count += 1
                        result['alerts'].append({
                            'type': 'unknown_person',
                            'area_id': area_config.get('area_id', stream_id),
                            'reason': '敏感区域检测到陌生人',
                            'confidence': face.get('score', 1.0)
                        })
                        
                        if self.alert_manager:
                            self.alert_manager.add_alert(
                                alert_type='unknown_access',
                                zone_id=area_config.get('area_id', stream_id),
                                camera_id=stream_id,
                                confidence=face.get('score', 1.0),
                                details={'reason': '敏感区域检测到陌生人'}
                            )
                
                recognized_faces.append(face_info)
        
        result['faces'] = recognized_faces
        result['unauthorized_count'] = unauthorized_count
        
        # 3. 行为分析（可疑行为检测）
        behavior_results = self.behavior_analyzer.analyze_frame(frame)
        result['behaviors'] = behavior_results
        
        # 如果检测到可疑行为，触发报警
        suspicious_behaviors = ['falling', 'fighting', 'running']
        for behavior in behavior_results:
            if behavior.get('type') in suspicious_behaviors:
                result['alerts'].append({
                    'type': 'suspicious_behavior',
                    'behavior': behavior.get('type'),
                    'confidence': behavior.get('confidence', 0)
                })
                
                if self.alert_manager:
                    self.alert_manager.add_alert(
                        alert_type=behavior.get('type'),
                        zone_id=stream_id,
                        camera_id=stream_id,
                        confidence=behavior.get('confidence', 0)
                    )
        
        return result
    
    def _extract_face_image(self, frame: np.ndarray, bbox: List) -> Optional[np.ndarray]:
        """从完整图像中提取人脸区域"""
        if bbox is None or len(bbox) < 4:
            return None
        
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]
        
        # 边界检查
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 > x1 and y2 > y1:
            return frame[y1:y2, x1:x2]
        return None


def create_video_processor(config: Dict) -> VideoProcessor:
    """工厂函数：创建视频处理器"""
    return VideoProcessor(
        output_dir=config.get('output_dir', 'data/videos'),
        snapshot_dir=config.get('snapshot_dir', 'data/snapshots'),
        max_concurrent=config.get('max_concurrent_streams', 16),
        frame_skip=config.get('frame_skip', 1)
    )

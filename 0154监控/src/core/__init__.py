# -*- coding: utf-8 -*-
"""
智能监控系统 - 核心模块初始化
"""

__version__ = "1.0.0"
__author__ = "SmartAreaMonitor Team"

from .face_recognizer import FaceRecognizer
from .behavior_analyzer import BehaviorAnalyzer
from .video_processor import VideoProcessor
from .alert_manager import AlertManager
from .skeleton_recognizer import SkeletonActionRecognizer

__all__ = [
    "FaceRecognizer",
    "BehaviorAnalyzer",
    "VideoProcessor",
    "AlertManager",
    "SkeletonActionRecognizer",
]

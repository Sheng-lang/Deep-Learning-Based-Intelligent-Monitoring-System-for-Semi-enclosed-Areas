# -*- coding: utf-8 -*-
"""
智能监控系统主入口
"""

import os
import sys
import signal
import argparse
import logging
import yaml
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.utils.logger import setup_logger
from src.core import FaceRecognizer, BehaviorAnalyzer, VideoProcessor, AlertManager
from src.db import create_database
from src.api.app import create_app

logger = None


class SmartMonitorSystem:
    """智能监控系统主类"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = None
        self.running = False
        
        # 核心组件
        self.face_recognizer = None
        self.behavior_analyzer = None
        self.video_processor = None
        self.alert_manager = None
        self.db = None
        self.app = None
    
    def load_config(self):
        """加载配置"""
        if not os.path.exists(self.config_path):
            print(f"Config file not found: {self.config_path}")
            sys.exit(1)
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 设置日志
        global logger
        log_config = self.config.get('logging', {})
        logger = setup_logger(
            name='smart_monitor',
            log_file=log_config.get('file', 'logs/app.log'),
            level=getattr(logging, log_config.get('level', 'INFO'))
        )
        
        logger.info(f"Config loaded from {self.config_path}")
    
    def initialize(self):
        """初始化系统组件"""
        logger.info("Initializing system components...")
        
        # 初始化数据库
        db_config = self.config.get('database', {})
        if db_config:
            try:
                self.db = create_database(db_config)
                logger.info("Database initialized")
            except Exception as e:
                logger.warning(f"Database initialization failed: {e}")
        
        # 初始化人脸识别器
        face_config = self.config.get('face', {})
        try:
            self.face_recognizer = FaceRecognizer(
                detection_threshold=face_config.get('detection_threshold', 0.9),
                recognition_threshold=face_config.get('recognition_threshold', 0.75),
                device=face_config.get('device', 'cuda'),
                face_db_path=face_config.get('face_db_path', 'data/face_db'),
                permission_config=face_config.get('permission', {})
            )
            logger.info("Face recognizer initialized")
        except Exception as e:
            logger.warning(f"Face recognizer initialization failed: {e}")
        
        # 初始化行为分析器
        detection_config = self.config.get('detection', {})
        behavior_config = self.config.get('behavior', {})
        try:
            self.behavior_analyzer = BehaviorAnalyzer(
                model_path=detection_config.get('model_path', 'models/yolov8n.pt'),
                pose_model_path=behavior_config.get('pose_model_path', 'models/yolov8n-pose.pt'),
                use_skeleton_recognition=behavior_config.get('use_skeleton_recognition', False),
                skeleton_model_path=behavior_config.get('skeleton_model_path', 'models/weights/agcn-joint.pth'),
                skeleton_device=behavior_config.get('skeleton_device', 'cpu'),
                skeleton_alert_threshold=behavior_config.get('skeleton_alert_threshold', 0.6),
                device=detection_config.get('device', 'cuda'),
                conf_threshold=detection_config.get('conf_threshold', 0.5),
                loitering_threshold=behavior_config.get('loitering_threshold', 60),
                climbing_threshold=behavior_config.get('climbing_threshold', 0.7),
                abandoned_timeout=behavior_config.get('abandoned_timeout', 300)
            )
            logger.info("Behavior analyzer initialized")
        except Exception as e:
            logger.warning(f"Behavior analyzer initialization failed: {e}")
        
        # 初始化视频处理器
        video_config = self.config.get('video', {})
        try:
            self.video_processor = VideoProcessor(
                output_dir=video_config.get('output_dir', 'data/videos'),
                snapshot_dir=video_config.get('snapshot_dir', 'data/snapshots'),
                max_concurrent=video_config.get('max_concurrent_streams', 16)
            )
            logger.info("Video processor initialized")
        except Exception as e:
            logger.warning(f"Video processor initialization failed: {e}")
        
        # 初始化报警管理器
        alert_config = self.config.get('alert', {})
        try:
            self.alert_manager = AlertManager(
                sound_enabled=alert_config.get('sound_enabled', True),
                light_enabled=alert_config.get('light_enabled', True),
                sms_enabled=alert_config.get('sms_enabled', False),
                email_enabled=alert_config.get('email_enabled', True),
                push_enabled=alert_config.get('push_enabled', True),
                cooldown=alert_config.get('alert_cooldown', 30)
            )
            logger.info("Alert manager initialized")
        except Exception as e:
            logger.warning(f"Alert manager initialization failed: {e}")
        
        # 初始化Flask应用
        try:
            self.app, self.socketio = create_app(self.config_path)
            logger.info("Flask application initialized")
        except Exception as e:
            logger.warning(f"Flask application initialization failed: {e}")
    
    def start(self):
        """启动系统"""
        logger.info("Starting Smart Monitor System...")
        self.running = True
        
        # 启动Flask服务器
        app_config = self.config.get('app', {})
        host = app_config.get('host', '0.0.0.0')
        port = app_config.get('port', 8080)
        
        logger.info(f"Server starting on {host}:{port}")
        
        # 注册信号处理器
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        
        try:
            self.socketio.run(
                self.app,
                host=host,
                port=port,
                debug=app_config.get('debug', False),
                allow_unsafe_werkzeug=True
            )
        except Exception as e:
            logger.error(f"Server error: {e}")
            self.stop()
    
    def stop(self):
        """停止系统"""
        logger.info("Stopping Smart Monitor System...")
        self.running = False
        
        # 释放资源
        if self.video_processor:
            self.video_processor.release_all()
        
        if self.alert_manager:
            self.alert_manager.stop()
        
        if self.db:
            self.db.disconnect()
        
        logger.info("System stopped")
    
    def _signal_handler(self, signum, frame):
        """信号处理器"""
        logger.info(f"Received signal {signum}")
        self.stop()
        sys.exit(0)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Smart Area Monitor System')
    parser.add_argument('-c', '--config', default='config.yaml', help='Config file path')
    parser.add_argument('--host', default=None, help='Server host')
    parser.add_argument('--port', type=int, default=None, help='Server port')
    args = parser.parse_args()
    
    # 创建并启动系统
    system = SmartMonitorSystem(args.config)
    system.load_config()
    
    # 命令行参数覆盖配置
    if args.host:
        system.config['app']['host'] = args.host
    if args.port:
        system.config['app']['port'] = args.port
    
    system.initialize()
    system.start()


if __name__ == '__main__':
    main()

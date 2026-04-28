# -*- coding: utf-8 -*-
"""
Flask应用主文件
"""

import os
import logging
import yaml
import json
import numpy as np
from flask import Flask, jsonify, redirect
from flask_cors import CORS
from flask_socketio import SocketIO

from .routes import register_routes


class NumpyEncoder(json.JSONEncoder):
    """自定义JSON编码器，处理numpy类型"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)

logger = logging.getLogger(__name__)


def create_app(config_path: str = "config.yaml") -> Flask:
    """
    创建Flask应用
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        Flask应用实例
    """
    # 加载配置
    config = load_config(config_path)
    
    # 创建应用
    web_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "web"))
    app = Flask(__name__, static_folder=web_dir, static_url_path="")

    # 允许上传大图片（Base64编码后约增33%，限制50MB）
    app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024

    # 注册自定义JSON编码器，解决numpy类型序列化问题
    app.json_encoder = NumpyEncoder

    # Web入口：访问 / 自动跳转登录页
    @app.route("/", methods=["GET", "POST"])
    def index():
        return redirect("/login.html")
    
    # 配置CORS
    CORS(app, resources={
        r"/api/*": {
            "origins": "*",
            "methods": ["GET", "POST", "PUT", "DELETE", "OPTIONS"],
            "allow_headers": ["Content-Type", "Authorization"]
        }
    })
    
    # 配置SocketIO
    socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')
    
    # 注册路由
    register_routes(app, {})
    
    # 配置日志
    configure_logging(app, config)
    
    logger.info("Flask application created")
    
    return app, socketio


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    return {}


def configure_logging(app: Flask, config: dict):
    """配置日志"""
    log_config = config.get('logging', {})
    level = log_config.get('level', 'INFO')
    log_format = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    logging.basicConfig(
        level=getattr(logging, level),
        format=log_format
    )
    
    # 文件日志
    log_file = log_config.get('file')
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, level))
        file_handler.setFormatter(logging.Formatter(log_format))
        logging.getLogger().addHandler(file_handler)


def run_server(host: str = "0.0.0.0", port: int = 8080):
    """运行服务器"""
    app, socketio = create_app()
    
    logger.info(f"Starting server on {host}:{port}")
    socketio.run(app, host=host, port=port, debug=False)


if __name__ == '__main__':
    run_server()

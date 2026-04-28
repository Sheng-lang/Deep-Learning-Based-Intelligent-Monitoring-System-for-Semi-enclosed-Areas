# -*- coding: utf-8 -*-
"""
工具模块
"""

import os
import json
import logging
import yaml
import hashlib
import base64
from typing import Dict, Any
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> Dict:
    """加载配置文件"""
    if not os.path.exists(config_path):
        logger.warning(f"Config file not found: {config_path}")
        return {}
    
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def save_config(config: Dict, config_path: str = "config.yaml"):
    """保存配置文件"""
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True)


def ensure_dir(directory: str):
    """确保目录存在"""
    os.makedirs(directory, exist_ok=True)


def get_file_hash(filepath: str) -> str:
    """获取文件哈希"""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def encode_image_to_base64(image_path: str) -> str:
    """将图片编码为Base64"""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')


def decode_base64_to_image(base64_str: str, output_path: str) -> bool:
    """将Base64解码为图片"""
    try:
        image_data = base64.b64decode(base64_str)
        with open(output_path, "wb") as f:
            f.write(image_data)
        return True
    except Exception as e:
        logger.error(f"Failed to decode image: {e}")
        return False


def format_timestamp(timestamp: float = None) -> str:
    """格式化时间戳"""
    if timestamp is None:
        timestamp = datetime.now().timestamp()
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def get_date_range(days: int = 7) -> tuple:
    """获取日期范围"""
    end_date = datetime.now()
    start_date = datetime.now() - datetime.timedelta(days=days)
    return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")


class ConfigManager:
    """配置管理器"""
    
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = load_config(config_path)
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置项"""
        keys = key.split('.')
        value = self.config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            if value is None:
                return default
        return value
    
    def set(self, key: str, value: Any):
        """设置配置项"""
        keys = key.split('.')
        config = self.config
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        config[keys[-1]] = value
    
    def save(self):
        """保存配置"""
        save_config(self.config, self.config_path)
    
    def reload(self):
        """重新加载配置"""
        self.config = load_config(self.config_path)


class DateTimeEncoder(json.JSONEncoder):
    """JSON日期时间编码器"""
    
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)


def to_json(data: Dict) -> str:
    """转换为JSON字符串"""
    return json.dumps(data, cls=DateTimeEncoder, ensure_ascii=False)


def from_json(json_str: str) -> Dict:
    """从JSON字符串解析"""
    return json.loads(json_str)


class SingletonMeta(type):
    """单例模式元类"""
    
    _instances = {}
    
    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]

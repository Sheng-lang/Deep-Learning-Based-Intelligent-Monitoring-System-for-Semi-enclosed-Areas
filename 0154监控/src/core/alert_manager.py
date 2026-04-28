# -*- coding: utf-8 -*-
"""
报警管理模块
支持多种报警方式：声光报警、短信通知、邮件通知、WebSocket推送
"""

import os
import cv2
import threading
import time
import logging
import json
import queue
from typing import List, Optional, Dict, Callable
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


class AlertManager:
    """报警管理器"""
    
    def __init__(
        self,
        sound_enabled: bool = True,
        light_enabled: bool = True,
        sms_enabled: bool = False,
        email_enabled: bool = True,
        push_enabled: bool = True,
        cooldown: int = 30
    ):
        """
        初始化报警管理器
        
        Args:
            sound_enabled: 声音报警
            light_enabled: 灯光报警
            sms_enabled: 短信通知
            email_enabled: 邮件通知
            push_enabled: WebSocket推送
            cooldown: 同一区域报警冷却时间(秒)
        """
        self.sound_enabled = sound_enabled
        self.light_enabled = light_enabled
        self.sms_enabled = sms_enabled
        self.email_enabled = email_enabled
        self.push_enabled = push_enabled
        self.cooldown = cooldown
        
        # 报警队列
        self.alert_queue: queue.Queue = queue.Queue()
        
        # 报警历史
        self.alert_history: List[Dict] = []
        self.max_history = 1000
        
        # 最后报警时间
        self.last_alert_time: Dict[str, float] = {}
        
        # 回调函数
        self.callbacks: List[Callable] = []
        
        # 通知器
        self.notifiers: Dict[str, object] = {}
        
        # 启动报警处理线程
        self.running = True
        self.process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.process_thread.start()
        
        logger.info("AlertManager initialized")
    
    def register_notifier(self, name: str, notifier: object):
        """注册通知器"""
        self.notifiers[name] = notifier
    
    def register_callback(self, callback: Callable):
        """注册报警回调"""
        self.callbacks.append(callback)
    
    def add_alert(
        self,
        alert_type: str,
        zone_id: str,
        camera_id: str,
        confidence: float,
        details: Optional[Dict] = None,
        snapshot: Optional[np.ndarray] = None
    ) -> str:
        """
        添加报警
        
        Args:
            alert_type: 报警类型
            zone_id: 区域ID
            camera_id: 摄像头ID
            confidence: 置信度
            details: 详细信息
            snapshot: 快照图像
            
        Returns:
            报警ID
        """
        # 检查冷却时间
        alert_key = f"{zone_id}:{alert_type}"
        current_time = time.time()
        
        if alert_key in self.last_alert_time:
            if current_time - self.last_alert_time[alert_key] < self.cooldown:
                logger.debug(f"Alert in cooldown: {alert_key}")
                return ""
        
        # 创建报警记录
        alert_id = f"alert_{int(current_time * 1000)}"
        
        alert = {
            'alert_id': alert_id,
            'type': alert_type,
            'zone_id': zone_id,
            'camera_id': camera_id,
            'confidence': confidence,
            'details': details or {},
            'snapshot': snapshot,
            'timestamp': current_time,
            'status': 'pending'
        }
        
        # 添加到队列
        self.alert_queue.put(alert)
        
        # 更新最后报警时间
        self.last_alert_time[alert_key] = current_time
        
        # 保存到历史
        self.alert_history.append(alert)
        if len(self.alert_history) > self.max_history:
            self.alert_history.pop(0)
        
        logger.info(f"Alert added: {alert_type} in zone {zone_id}")
        
        return alert_id
    
    def _process_loop(self):
        """报警处理循环"""
        while self.running:
            try:
                alert = self.alert_queue.get(timeout=1.0)
                self._process_alert(alert)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Alert processing error: {e}")
    
    def _process_alert(self, alert: Dict):
        """处理报警"""
        alert_type = alert['type']
        
        # 声光报警
        if self.sound_enabled:
            self._play_alert_sound(alert_type)
        
        if self.light_enabled:
            self._trigger_light(alert_type)
        
        # 通知
        if self.sms_enabled:
            self._send_sms(alert)
        
        if self.email_enabled:
            self._send_email(alert)
        
        if self.push_enabled:
            self._push_notification(alert)
        
        # 调用回调
        for callback in self.callbacks:
            try:
                callback(alert)
            except Exception as e:
                logger.error(f"Callback error: {e}")
        
        logger.info(f"Alert processed: {alert['alert_id']}")
    
    def _play_alert_sound(self, alert_type: str):
        """播放报警声音"""
        # 简化实现 - 实际应用中需要音频播放库
        logger.debug(f"Playing alert sound for: {alert_type}")
    
    def _trigger_light(self, alert_type: str):
        """触发灯光报警"""
        # 简化实现 - 实际应用中需要GPIO控制
        logger.debug(f"Triggering light for: {alert_type}")
    
    def _send_sms(self, alert: Dict):
        """发送短信"""
        # 简化实现 - 需要集成短信服务
        logger.debug(f"Sending SMS for: {alert['alert_id']}")
    
    def _send_email(self, alert: Dict):
        """发送邮件"""
        # 使用邮件通知器
        email_notifier = self.notifiers.get('email')
        if email_notifier and hasattr(email_notifier, 'send'):
            try:
                alert_type = alert.get('type', '未知')
                camera_id = alert.get('camera_id', '未知')
                confidence = alert.get('confidence', 0)
                details = alert.get('details', {})
                timestamp = alert.get('timestamp', '')
                
                subject = f"⚠️ 安全报警: {alert_type}"
                body = f"""
报警类型: {alert_type}
摄像头: {camera_id}
置信度: {confidence:.2%}
时间: {timestamp}

详细信息:
{details}
                """
                
                email_notifier.send('', subject, body)
                logger.info(f"Email alert sent: {alert_type}")
            except Exception as e:
                logger.error(f"Failed to send email: {e}")
        else:
            logger.debug(f"Email notifier not available")
    
    def _push_notification(self, alert: Dict):
        """推送通知"""
        # 简化实现 - 需要WebSocket支持
        logger.debug(f"Pushing notification for: {alert['alert_id']}")
    
    def get_alerts(
        self,
        zone_id: Optional[str] = None,
        alert_type: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict]:
        """
        获取报警记录
        
        Args:
            zone_id: 区域ID过滤
            alert_type: 报警类型过滤
            status: 状态过滤
            limit: 返回数量限制
            
        Returns:
            报警记录列表
        """
        results = self.alert_history.copy()
        
        if zone_id:
            results = [a for a in results if a.get('zone_id') == zone_id]
        
        if alert_type:
            results = [a for a in results if a.get('type') == alert_type]
        
        if status:
            results = [a for a in results if a.get('status') == status]
        
        return results[-limit:]
    
    def update_alert_status(
        self,
        alert_id: str,
        status: str,
        handled_by: Optional[str] = None
    ) -> bool:
        """
        更新报警状态
        
        Args:
            alert_id: 报警ID
            status: 新状态
            handled_by: 处理人
            
        Returns:
            是否更新成功
        """
        for alert in self.alert_history:
            if alert.get('alert_id') == alert_id:
                alert['status'] = status
                if handled_by:
                    alert['handled_by'] = handled_by
                alert['handled_at'] = time.time()
                return True
        
        return False
    
    def get_statistics(self) -> Dict:
        """获取报警统计"""
        total = len(self.alert_history)
        
        type_counts = {}
        status_counts = {}
        
        for alert in self.alert_history:
            t = alert.get('type', 'unknown')
            s = alert.get('status', 'unknown')
            
            type_counts[t] = type_counts.get(t, 0) + 1
            status_counts[s] = status_counts.get(s, 0) + 1
        
        return {
            'total': total,
            'by_type': type_counts,
            'by_status': status_counts
        }
    
    def clear_history(self):
        """清空报警历史"""
        self.alert_history.clear()
        logger.info("Alert history cleared")
    
    def stop(self):
        """停止报警管理器"""
        self.running = False
        if self.process_thread.is_alive():
            self.process_thread.join(timeout=2.0)
        logger.info("AlertManager stopped")


class SoundPlayer:
    """声音播放器"""
    
    def __init__(self):
        self.is_playing = False
    
    def play(self, sound_type: str = "alert"):
        """播放声音"""
        # 简化实现
        logger.debug(f"Playing sound: {sound_type}")
        self.is_playing = True
    
    def stop(self):
        """停止播放"""
        self.is_playing = False


class LightController:
    """灯光控制器"""
    
    def __init__(self):
        self.is_on = False
    
    def turn_on(self):
        """打开灯光"""
        self.is_on = True
        logger.debug("Light turned on")
    
    def turn_off(self):
        """关闭灯光"""
        self.is_on = False
        logger.debug("Light turned off")
    
    def blink(self, times: int = 3):
        """闪烁"""
        for _ in range(times):
            self.turn_on()
            time.sleep(0.2)
            self.turn_off()
            time.sleep(0.2)


class SMSNotifier:
    """短信通知器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.enabled = False
    
    def send(self, phone: str, message: str) -> bool:
        """发送短信"""
        if not self.enabled:
            logger.debug(f"SMS (disabled): {phone} - {message}")
            return True
        
        # 实现短信发送逻辑
        logger.info(f"SMS sent to {phone}")
        return True


class EmailNotifier:
    """邮件通知器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.enabled = False
        
        # 检查配置
        if config.get('host') and config.get('username') and config.get('password'):
            self.enabled = True
            self.host = config.get('host', 'smtp.qq.com')
            self.port = config.get('port', 465)
            self.username = config.get('username', '')
            self.password = config.get('password', '')
            self.use_ssl = config.get('use_ssl', True)
            self.from_name = config.get('from_name', '智能监控系统')
            self.recipients = config.get('recipients', '')
            logger.info(f"EmailNotifier enabled: {self.username} -> {self.recipients}")
    
    def send(self, to: str, subject: str, body: str) -> bool:
        """发送邮件"""
        if not self.enabled:
            logger.debug(f"Email (disabled): {to} - {subject}")
            return True
        
        try:
            import smtplib
            from email.mime.text import MIMEText
            from email.mime.multipart import MIMEMultipart
            from email.header import Header
            
            # 创建邮件
            msg = MIMEMultipart('alternative')
            msg['From'] = f"{self.from_name} <{self.username}>"
            msg['To'] = to if to else self.recipients
            msg['Subject'] = Header(subject, 'utf-8')
            
            # HTML邮件内容
            html_body = f"""
            <html>
            <head>
                <style>
                    body {{ font-family: Arial, sans-serif; }}
                    .alert {{ background: #ff4444; color: white; padding: 15px; border-radius: 5px; }}
                    .info {{ margin: 10px 0; }}
                </style>
            </head>
            <body>
                <div class="alert">
                    <h2>⚠️ 安全报警通知</h2>
                </div>
                <div class="info">
                    <p><strong>类型：</strong>{subject}</p>
                    <p><strong>详情：</strong></p>
                    <pre>{body}</pre>
                </div>
                <hr>
                <p style="color: #888; font-size: 12px;">
                    此邮件由智能监控系统自动发送<br>
                    发送时间：{time.strftime('%Y-%m-%d %H:%M:%S')}
                </p>
            </body>
            </html>
            """
            
            msg.attach(MIMEText(html_body, 'html', 'utf-8'))
            
            # 发送邮件
            with smtplib.SMTP_SSL(self.host, self.port) as server:
                server.login(self.username, self.password)
                server.sendmail(
                    self.username,
                    [to] if to else self.recipients.split(','),
                    msg.as_string()
                )
            
            logger.info(f"✓ 邮件发送成功: {to} - {subject}")
            return True
            
        except Exception as e:
            logger.error(f"✗ 邮件发送失败: {e}")
            return False


class WebSocketPusher:
    """WebSocket推送器"""
    
    def __init__(self):
        self.clients = set()
    
    def add_client(self, client):
        """添加客户端"""
        self.clients.add(client)
    
    def remove_client(self, client):
        """移除客户端"""
        self.clients.discard(client)
    
    def broadcast(self, message: Dict):
        """广播消息"""
        # 简化实现
        logger.debug(f"Broadcasting: {message}")


def create_alert_manager(config: Dict) -> AlertManager:
    """工厂函数：创建报警管理器"""
    # 创建报警管理器
    alert_manager = AlertManager(
        sound_enabled=config.get('sound_enabled', True),
        light_enabled=config.get('light_enabled', True),
        sms_enabled=config.get('sms_enabled', False),
        email_enabled=config.get('email_enabled', True),
        push_enabled=config.get('push_enabled', True),
        cooldown=config.get('alert_cooldown', 30)
    )
    
    # 加载SMTP配置并注册邮件通知器
    smtp_config = config.get('smtp', {})
    if smtp_config.get('host') and smtp_config.get('username'):
        email_notifier = EmailNotifier(smtp_config)
        alert_manager.register_notifier('email', email_notifier)
        logger.info("Email notifier registered")
    
    return alert_manager

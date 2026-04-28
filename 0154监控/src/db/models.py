# -*- coding: utf-8 -*-
"""
数据库模块
定义数据模型和数据库操作
"""

import os
import json
import logging
from typing import List, Optional, Dict
from datetime import datetime
import pymysql
from pymysql.cursors import DictCursor
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class Database:
    """数据库连接管理"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.connection = None
    
    def connect(self):
        """建立数据库连接"""
        try:
            self.connection = pymysql.connect(
                host=self.config['host'],
                port=self.config['port'],
                user=self.config['username'],
                password=self.config['password'],
                database=self.config['database'],
                charset=self.config.get('charset', 'utf8mb4'),
                cursorclass=DictCursor
            )
            logger.info("Database connected")
            return True
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            return False
    
    def disconnect(self):
        """断开数据库连接"""
        if self.connection:
            self.connection.close()
            self.connection = None
            logger.info("Database disconnected")
    
    @contextmanager
    def cursor(self):
        """获取数据库游标"""
        cursor = self.connection.cursor()
        try:
            yield cursor
            self.connection.commit()
        except Exception as e:
            self.connection.rollback()
            raise e
        finally:
            cursor.close()
    
    def execute(self, sql: str, params: tuple = None) -> bool:
        """执行SQL语句"""
        try:
            with self.cursor() as cursor:
                cursor.execute(sql, params)
            return True
        except Exception as e:
            logger.error(f"SQL execution failed: {e}")
            return False
    
    def query(self, sql: str, params: tuple = None) -> List[Dict]:
        """查询数据"""
        try:
            with self.cursor() as cursor:
                cursor.execute(sql, params)
                return cursor.fetchall()
        except Exception as e:
            logger.error(f"SQL query failed: {e}")
            return []
    
    def create_tables(self):
        """创建数据库表"""
        tables_sql = [
            """
            CREATE TABLE IF NOT EXISTS persons (
                id INT PRIMARY KEY AUTO_INCREMENT,
                name VARCHAR(100) NOT NULL,
                face_encoding LONGTEXT,
                permission_level ENUM('admin', 'staff', 'visitor', 'unauthorized') DEFAULT 'unauthorized',
                phone VARCHAR(20),
                email VARCHAR(100),
                photo_path VARCHAR(255),
                department VARCHAR(100),
                employee_id VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_permission (permission_level),
                INDEX idx_name (name)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE IF NOT EXISTS zones (
                id INT PRIMARY KEY AUTO_INCREMENT,
                name VARCHAR(100) NOT NULL,
                description TEXT,
                roi_coords JSON,
                alert_enabled BOOLEAN DEFAULT TRUE,
                alert_level ENUM('low', 'medium', 'high') DEFAULT 'medium',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                INDEX idx_name (name)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE IF NOT EXISTS cameras (
                id INT PRIMARY KEY AUTO_INCREMENT,
                name VARCHAR(100) NOT NULL,
                rtsp_url VARCHAR(500),
                zone_id INT,
                status ENUM('online', 'offline', 'error') DEFAULT 'offline',
                location VARCHAR(100),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                FOREIGN KEY (zone_id) REFERENCES zones(id) ON DELETE SET NULL,
                INDEX idx_status (status),
                INDEX idx_zone (zone_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE IF NOT EXISTS alerts (
                id INT PRIMARY KEY AUTO_INCREMENT,
                camera_id INT,
                zone_id INT,
                person_id INT,
                alert_type ENUM('intrusion', 'loitering', 'climbing', 'abandoned', 'unauthorized', 'unauthorized_entry') DEFAULT 'intrusion',
                confidence FLOAT,
                snapshot_path VARCHAR(255),
                video_clip_path VARCHAR(255),
                status ENUM('pending', 'handled', 'false_positive') DEFAULT 'pending',
                handled_by INT,
                handle_note TEXT,
                handled_at TIMESTAMP NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (camera_id) REFERENCES cameras(id) ON DELETE SET NULL,
                FOREIGN KEY (zone_id) REFERENCES zones(id) ON DELETE SET NULL,
                FOREIGN KEY (person_id) REFERENCES persons(id) ON DELETE SET NULL,
                INDEX idx_status (status),
                INDEX idx_type (alert_type),
                INDEX idx_created (created_at)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE IF NOT EXISTS system_logs (
                id INT PRIMARY KEY AUTO_INCREMENT,
                level ENUM('INFO', 'WARNING', 'ERROR', 'CRITICAL') DEFAULT 'INFO',
                module VARCHAR(50),
                message TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                INDEX idx_level (level),
                INDEX idx_module (module)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """,
            """
            CREATE TABLE IF NOT EXISTS face_library (
                id INT PRIMARY KEY AUTO_INCREMENT,
                person_id INT NOT NULL,
                face_encoding LONGTEXT NOT NULL,
                image_path VARCHAR(255),
                quality_score FLOAT DEFAULT 1.0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (person_id) REFERENCES persons(id) ON DELETE CASCADE,
                INDEX idx_person (person_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
            """
        ]
        
        for sql in tables_sql:
            self.execute(sql)
        
        logger.info("Database tables created")


class PersonRepository:
    """人员数据仓库"""
    
    def __init__(self, db: Database):
        self.db = db
    
    def create(
        self,
        name: str,
        permission_level: str = 'unauthorized',
        phone: str = None,
        email: str = None,
        photo_path: str = None,
        department: str = None,
        employee_id: str = None,
        face_encoding: str = None
    ) -> Optional[int]:
        """创建人员"""
        sql = """
        INSERT INTO persons 
        (name, permission_level, phone, email, photo_path, department, employee_id, face_encoding)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """
        try:
            with self.db.cursor() as cursor:
                cursor.execute(sql, (
                    name, permission_level, phone, email, photo_path,
                    department, employee_id, face_encoding
                ))
                self.db.connection.commit()
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Failed to create person: {e}")
            return None
    
    def get_by_id(self, person_id: int) -> Optional[Dict]:
        """根据ID获取人员"""
        sql = "SELECT * FROM persons WHERE id = %s"
        results = self.db.query(sql, (person_id,))
        return results[0] if results else None
    
    def get_by_name(self, name: str) -> List[Dict]:
        """根据姓名获取人员"""
        sql = "SELECT * FROM persons WHERE name = %s"
        return self.db.query(sql, (name,))
    
    def get_by_permission(self, permission_level: str) -> List[Dict]:
        """根据权限获取人员列表"""
        sql = "SELECT * FROM persons WHERE permission_level = %s"
        return self.db.query(sql, (permission_level,))
    
    def list_all(self, limit: int = 100, offset: int = 0) -> List[Dict]:
        """获取所有人员"""
        sql = "SELECT * FROM persons ORDER BY id DESC LIMIT %s OFFSET %s"
        return self.db.query(sql, (limit, offset))
    
    def update(
        self,
        person_id: int,
        name: str = None,
        permission_level: str = None,
        phone: str = None,
        email: str = None,
        face_encoding: str = None
    ) -> bool:
        """更新人员信息"""
        fields = []
        values = []
        
        if name is not None:
            fields.append("name = %s")
            values.append(name)
        if permission_level is not None:
            fields.append("permission_level = %s")
            values.append(permission_level)
        if phone is not None:
            fields.append("phone = %s")
            values.append(phone)
        if email is not None:
            fields.append("email = %s")
            values.append(email)
        if face_encoding is not None:
            fields.append("face_encoding = %s")
            values.append(face_encoding)
        
        if not fields:
            return False
        
        values.append(person_id)
        sql = f"UPDATE persons SET {', '.join(fields)} WHERE id = %s"
        
        return self.db.execute(sql, tuple(values))
    
    def delete(self, person_id: int) -> bool:
        """删除人员"""
        sql = "DELETE FROM persons WHERE id = %s"
        return self.db.execute(sql, (person_id,))


class ZoneRepository:
    """监控区域数据仓库"""
    
    def __init__(self, db: Database):
        self.db = db
    
    def create(
        self,
        name: str,
        description: str = None,
        roi_coords: List = None,
        alert_enabled: bool = True,
        alert_level: str = 'medium'
    ) -> Optional[int]:
        """创建区域"""
        sql = """
        INSERT INTO zones (name, description, roi_coords, alert_enabled, alert_level)
        VALUES (%s, %s, %s, %s, %s)
        """
        try:
            roi_json = json.dumps(roi_coords) if roi_coords else None
            with self.db.cursor() as cursor:
                cursor.execute(sql, (name, description, roi_json, alert_enabled, alert_level))
                self.db.connection.commit()
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Failed to create zone: {e}")
            return None
    
    def get_by_id(self, zone_id: int) -> Optional[Dict]:
        """根据ID获取区域"""
        sql = "SELECT * FROM zones WHERE id = %s"
        results = self.db.query(sql, (zone_id,))
        return results[0] if results else None
    
    def list_all(self) -> List[Dict]:
        """获取所有区域"""
        sql = "SELECT * FROM zones ORDER BY id"
        return self.db.query(sql)
    
    def update(
        self,
        zone_id: int,
        name: str = None,
        description: str = None,
        roi_coords: List = None,
        alert_enabled: bool = None,
        alert_level: str = None
    ) -> bool:
        """更新区域信息"""
        fields = []
        values = []
        
        if name is not None:
            fields.append("name = %s")
            values.append(name)
        if description is not None:
            fields.append("description = %s")
            values.append(description)
        if roi_coords is not None:
            fields.append("roi_coords = %s")
            values.append(json.dumps(roi_coords))
        if alert_enabled is not None:
            fields.append("alert_enabled = %s")
            values.append(alert_enabled)
        if alert_level is not None:
            fields.append("alert_level = %s")
            values.append(alert_level)
        
        if not fields:
            return False
        
        values.append(zone_id)
        sql = f"UPDATE zones SET {', '.join(fields)} WHERE id = %s"
        
        return self.db.execute(sql, tuple(values))
    
    def delete(self, zone_id: int) -> bool:
        """删除区域"""
        sql = "DELETE FROM zones WHERE id = %s"
        return self.db.execute(sql, (zone_id,))


class CameraRepository:
    """摄像头数据仓库"""
    
    def __init__(self, db: Database):
        self.db = db
    
    def create(
        self,
        name: str,
        rtsp_url: str,
        zone_id: int = None,
        location: str = None
    ) -> Optional[int]:
        """创建摄像头"""
        sql = """
        INSERT INTO cameras (name, rtsp_url, zone_id, location)
        VALUES (%s, %s, %s, %s)
        """
        try:
            with self.db.cursor() as cursor:
                cursor.execute(sql, (name, rtsp_url, zone_id, location))
                self.db.connection.commit()
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Failed to create camera: {e}")
            return None
    
    def get_by_id(self, camera_id: int) -> Optional[Dict]:
        """根据ID获取摄像头"""
        sql = "SELECT * FROM cameras WHERE id = %s"
        results = self.db.query(sql, (camera_id,))
        return results[0] if results else None
    
    def list_all(self) -> List[Dict]:
        """获取所有摄像头"""
        sql = "SELECT * FROM cameras ORDER BY id"
        return self.db.query(sql)
    
    def list_by_zone(self, zone_id: int) -> List[Dict]:
        """获取指定区域的摄像头"""
        sql = "SELECT * FROM cameras WHERE zone_id = %s"
        return self.db.query(sql, (zone_id,))
    
    def update_status(self, camera_id: int, status: str) -> bool:
        """更新摄像头状态"""
        sql = "UPDATE cameras SET status = %s WHERE id = %s"
        return self.db.execute(sql, (status, camera_id))
    
    def delete(self, camera_id: int) -> bool:
        """删除摄像头"""
        sql = "DELETE FROM cameras WHERE id = %s"
        return self.db.execute(sql, (camera_id,))


class AlertRepository:
    """报警记录数据仓库"""
    
    def __init__(self, db: Database):
        self.db = db
    
    def create(
        self,
        camera_id: int = None,
        zone_id: int = None,
        person_id: int = None,
        alert_type: str = 'intrusion',
        confidence: float = 0.0,
        snapshot_path: str = None,
        video_clip_path: str = None
    ) -> Optional[int]:
        """创建报警记录"""
        sql = """
        INSERT INTO alerts 
        (camera_id, zone_id, person_id, alert_type, confidence, snapshot_path, video_clip_path)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        """
        try:
            with self.db.cursor() as cursor:
                cursor.execute(sql, (
                    camera_id, zone_id, person_id, alert_type,
                    confidence, snapshot_path, video_clip_path
                ))
                self.db.connection.commit()
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Failed to create alert: {e}")
            return None
    
    def get_by_id(self, alert_id: int) -> Optional[Dict]:
        """根据ID获取报警记录"""
        sql = "SELECT * FROM alerts WHERE id = %s"
        results = self.db.query(sql, (alert_id,))
        return results[0] if results else None
    
    def list_all(
        self,
        zone_id: int = None,
        alert_type: str = None,
        status: str = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[Dict]:
        """获取报警记录列表"""
        sql = "SELECT * FROM alerts WHERE 1=1"
        params = []
        
        if zone_id:
            sql += " AND zone_id = %s"
            params.append(zone_id)
        if alert_type:
            sql += " AND alert_type = %s"
            params.append(alert_type)
        if status:
            sql += " AND status = %s"
            params.append(status)
        
        sql += " ORDER BY created_at DESC LIMIT %s OFFSET %s"
        params.extend([limit, offset])
        
        return self.db.query(sql, tuple(params))
    
    def update_status(
        self,
        alert_id: int,
        status: str,
        handled_by: int = None,
        handle_note: str = None
    ) -> bool:
        """更新报警状态"""
        sql = """
        UPDATE alerts 
        SET status = %s, handled_by = %s, handle_note = %s, handled_at = NOW()
        WHERE id = %s
        """
        return self.db.execute(sql, (status, handled_by, handle_note, alert_id))
    
    def get_statistics(
        self,
        start_date: str = None,
        end_date: str = None,
        zone_id: int = None
    ) -> Dict:
        """获取报警统计"""
        sql = "SELECT COUNT(*) as total FROM alerts WHERE 1=1"
        params = []
        
        if start_date:
            sql += " AND created_at >= %s"
            params.append(start_date)
        if end_date:
            sql += " AND created_at <= %s"
            params.append(end_date)
        if zone_id:
            sql += " AND zone_id = %s"
            params.append(zone_id)
        
        result = self.db.query(sql, tuple(params))
        total = result[0]['total'] if result else 0
        
        # 按类型统计
        type_sql = """
        SELECT alert_type, COUNT(*) as count 
        FROM alerts WHERE 1=1
        """
        type_params = []
        if start_date:
            type_sql += " AND created_at >= %s"
            type_params.append(start_date)
        if end_date:
            type_sql += " AND created_at <= %s"
            type_params.append(end_date)
        if zone_id:
            type_sql += " AND zone_id = %s"
            type_params.append(zone_id)
        type_sql += " GROUP BY alert_type"
        
        type_results = self.db.query(type_sql, tuple(type_params))
        
        return {
            'total': total,
            'by_type': {r['alert_type']: r['count'] for r in type_results}
        }


class LogRepository:
    """系统日志数据仓库"""
    
    def __init__(self, db: Database):
        self.db = db
    
    def create(self, level: str, module: str, message: str) -> bool:
        """创建日志"""
        sql = "INSERT INTO system_logs (level, module, message) VALUES (%s, %s, %s)"
        return self.db.execute(sql, (level, module, message))
    
    def list_all(self, level: str = None, limit: int = 100) -> List[Dict]:
        """获取日志列表"""
        sql = "SELECT * FROM system_logs"
        params = []
        
        if level:
            sql += " WHERE level = %s"
            params.append(level)
        
        sql += " ORDER BY created_at DESC LIMIT %s"
        params.append(limit)
        
        return self.db.query(sql, tuple(params))
    
    def clear_old_logs(self, days: int = 30) -> bool:
        """清理旧日志"""
        sql = "DELETE FROM system_logs WHERE created_at < DATE_SUB(NOW(), INTERVAL %s DAY)"
        return self.db.execute(sql, (days,))


def create_database(config: Dict) -> Database:
    """工厂函数：创建数据库连接"""
    db = Database(config)
    db.connect()
    db.create_tables()
    return db

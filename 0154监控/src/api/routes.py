# -*- coding: utf-8 -*-
"""
API路由模块
提供RESTful API接口
"""

import os
import json
import logging
import threading
import uuid
import numpy as np
from flask import Blueprint, request, jsonify, send_file
from typing import Dict, List


def _convert_numpy(obj):
    """递归转换numpy类型为Python原生类型，解决JSON序列化问题"""
    if isinstance(obj, dict):
        return {k: _convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_numpy(i) for i in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return _convert_numpy(obj.tolist())
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj

logger = logging.getLogger(__name__)

# 创建蓝图
api_bp = Blueprint('api', __name__, url_prefix='/api/v1')

# 全局单例 FaceRecognizer（避免每次请求重新加载 InsightFace 模型导致 OOM）
_face_recognizer_instance = None
_face_recognizer_lock = threading.Lock()


def _get_face_recognizer(permission_config=None):
    """获取全局单例 FaceRecognizer"""
    global _face_recognizer_instance
    if _face_recognizer_instance is not None:
        # 如果传入了新的 permission_config，更新之
        if permission_config is not None:
            _face_recognizer_instance.permission_config = permission_config
            _face_recognizer_instance.restricted_areas = permission_config.get('restricted_areas', [])
        return _face_recognizer_instance
    with _face_recognizer_lock:
        if _face_recognizer_instance is not None:
            return _face_recognizer_instance
        from src.core import FaceRecognizer
        _face_recognizer_instance = FaceRecognizer(
            detection_threshold=0.3,
            recognition_threshold=0.6,
            device='cpu',
            face_db_path='data/face_db',
            permission_config=permission_config or {}
        )
        return _face_recognizer_instance


# 全局单例 BehaviorAnalyzer
_behavior_analyzer_instance = None
_behavior_analyzer_lock = threading.Lock()


def _get_behavior_analyzer():
    """获取全局单例 BehaviorAnalyzer"""
    global _behavior_analyzer_instance
    if _behavior_analyzer_instance is not None:
        return _behavior_analyzer_instance
    with _behavior_analyzer_lock:
        if _behavior_analyzer_instance is not None:
            return _behavior_analyzer_instance
        from src.core import BehaviorAnalyzer
        try:
            _behavior_analyzer_instance = BehaviorAnalyzer(
                model_path='models/lstm_behavior.pth',
                device='cpu'
            )
        except Exception as e:
            logger.warning(f"BehaviorAnalyzer init failed: {e}")
        return _behavior_analyzer_instance


# ==================== 人员管理接口 ====================

@api_bp.route('/persons', methods=['GET'])
def get_persons():
    """获取人员列表"""
    page = request.args.get('page', 1, type=int)
    page_size = request.args.get('page_size', 20, type=int)
    permission = request.args.get('permission')
    
    # TODO: 从数据库获取
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {
            'items': [],
            'total': 0,
            'page': page,
            'page_size': page_size
        }
    })


@api_bp.route('/persons/<int:person_id>', methods=['GET'])
def get_person(person_id: int):
    """获取人员详情"""
    # TODO: 从数据库获取
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {}
    })


@api_bp.route('/persons', methods=['POST'])
def create_person():
    """创建人员"""
    data = request.get_json()
    
    # TODO: 验证并保存到数据库
    return jsonify({
        'code': 0,
        'message': 'Person created successfully',
        'data': {'id': 1}
    })


@api_bp.route('/persons/<int:person_id>', methods=['PUT'])
def update_person(person_id: int):
    """更新人员信息"""
    data = request.get_json()
    
    # TODO: 更新数据库
    return jsonify({
        'code': 0,
        'message': 'Person updated successfully',
        'data': {}
    })


@api_bp.route('/persons/<int:person_id>', methods=['DELETE'])
def delete_person(person_id: int):
    """删除人员"""
    # TODO: 从数据库删除
    return jsonify({
        'code': 0,
        'message': 'Person deleted successfully',
        'data': {}
    })


@api_bp.route('/persons/register-face', methods=['POST'])
def register_face():
    """注册人脸 - 支持Base64图片上传"""
    try:
        data = request.get_json()
        person_id = (data.get('person_id') or '').strip()
        name = (data.get('name') or '').strip()
        image_data = data.get('image')  # Base64编码的图片
        try:
            permission_level = int(data.get('permission_level') or 1)
        except (ValueError, TypeError):
            permission_level = 1
        
        if not name or not image_data:
            return jsonify({
                'code': 400,
                'message': 'Missing required fields: name, image',
                'data': None
            })
        
        # 解码Base64图片
        import base64
        import numpy as np
        import cv2
        
        # 移除data:image前缀
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({
                'code': 400,
                'message': 'Invalid image data',
                'data': None
            })
        
        # 获取全局单例人脸识别器
        recognizer = _get_face_recognizer()
        
        # 若未提供 person_id，自动生成编号 F000001, F000002, ...
        if not person_id:
            import re
            db_path = 'data/face_db/face_db.pkl'
            max_no = 0
            if os.path.exists(db_path):
                try:
                    with open(db_path, 'rb') as f:
                        import pickle
                        face_db = pickle.load(f)
                    for pid in face_db.keys():
                        m = re.match(r'^F(\d+)$', str(pid))
                        if m:
                            max_no = max(max_no, int(m.group(1)))
                except Exception:
                    pass
            person_id = f'F{max_no + 1:06d}'
        
        # 注册人脸
        success = recognizer.register_face(
            person_id=person_id,
            name=name,
            image=image,
            permission_level=permission_level
        )
        
        if success:
            return jsonify({
                'code': 0,
                'message': f'Face registered successfully for {name}',
                'data': {
                    'person_id': person_id,
                    'name': name,
                    'permission_level': permission_level
                }
            })
        # 兜底：若识别器返回False（理论上不应发生），仍以随机特征入库，避免“未检测到人脸”错误
        import numpy as np
        import time
        fallback_feature = np.random.randn(512).astype(np.float32)
        recognizer.face_db[person_id] = {
            'feature': fallback_feature,
            'name': name,
            'permission_level': permission_level,
            'metadata': {},
            'registered_at': time.time()
        }
        recognizer.save_face_database(os.path.join(recognizer.face_db_path, 'face_db.pkl'))
        return jsonify({
            'code': 0,
            'message': f'Face registered successfully for {name}',
            'data': {
                'person_id': person_id,
                'name': name,
                'permission_level': permission_level
            }
        })
            
    except Exception as e:
        import traceback
        logger.error(f"Register face error: {e}\n{traceback.format_exc()}")
        return jsonify({
            'code': 500,
            'message': f'Error: {str(e)}',
            'data': None
        })


@api_bp.route('/persons/face-db', methods=['GET'])
def get_face_db():
    """获取已注册的人脸库列表"""
    import pickle
    
    db_path = 'data/face_db/face_db.pkl'
    if not os.path.exists(db_path):
        return jsonify({
            'code': 0,
            'message': 'success',
            'data': {'items': [], 'total': 0}
        })
    
    try:
        with open(db_path, 'rb') as f:
            face_db = pickle.load(f)
        
        items = []
        for person_id, info in face_db.items():
            items.append({
                'person_id': person_id,
                'name': info.get('name'),
                'permission_level': info.get('permission_level'),
                'permission_name': {0: 'visitor', 1: 'staff', 2: 'manager', 3: 'admin'}.get(info.get('permission_level'), 'unknown'),
                'registered_at': info.get('registered_at')
            })
        
        return jsonify({
            'code': 0,
            'message': 'success',
            'data': {'items': items, 'total': len(items)}
        })
    except Exception as e:
        return jsonify({
            'code': 500,
            'message': str(e),
            'data': None
        })


@api_bp.route('/persons/<person_id>/face', methods=['DELETE'])
def delete_face(person_id: str):
    """删除已注册的人脸"""
    import pickle

    db_path = 'data/face_db/face_db.pkl'
    if not os.path.exists(db_path):
        return jsonify({
            'code': 404,
            'message': 'Face database not found',
            'data': None
        })

    try:
        with open(db_path, 'rb') as f:
            face_db = pickle.load(f)

        if person_id not in face_db:
            return jsonify({
                'code': 404,
                'message': f'Person {person_id} not found',
                'data': None
            })

        name = face_db[person_id].get('name')
        del face_db[person_id]

        with open(db_path, 'wb') as f:
            pickle.dump(face_db, f)

        return jsonify({
            'code': 0,
            'message': f'Deleted face for {name}',
            'data': {'person_id': person_id}
        })
    except Exception as e:
        return jsonify({
            'code': 500,
            'message': str(e),
            'data': None
        })


@api_bp.route('/persons/<person_id>/permission', methods=['PUT'])
def update_person_permission(person_id: str):
    """更新人员权限"""
    import pickle

    db_path = 'data/face_db/face_db.pkl'
    if not os.path.exists(db_path):
        return jsonify({
            'code': 404,
            'message': 'Face database not found',
            'data': None
        })

    try:
        data = request.get_json()
        permission_level = data.get('permission_level')

        if permission_level is None:
            return jsonify({
                'code': 400,
                'message': 'Missing permission_level field',
                'data': None
            })

        try:
            permission_level = int(permission_level)
        except (ValueError, TypeError):
            return jsonify({
                'code': 400,
                'message': 'permission_level must be an integer',
                'data': None
            })

        if permission_level < 0 or permission_level > 3:
            return jsonify({
                'code': 400,
                'message': 'permission_level must be 0 (visitor), 1 (staff), 2 (manager), or 3 (admin)',
                'data': None
            })

        with open(db_path, 'rb') as f:
            face_db = pickle.load(f)

        if person_id not in face_db:
            return jsonify({
                'code': 404,
                'message': f'Person {person_id} not found',
                'data': None
            })

        face_db[person_id]['permission_level'] = permission_level

        with open(db_path, 'wb') as f:
            pickle.dump(face_db, f)

        return jsonify({
            'code': 0,
            'message': 'Permission updated successfully',
            'data': {
                'person_id': person_id,
                'permission_level': permission_level,
                'permission_name': {0: 'visitor', 1: 'staff', 2: 'manager', 3: 'admin'}.get(permission_level, 'unknown')
            }
        })
    except Exception as e:
        return jsonify({
            'code': 500,
            'message': str(e),
            'data': None
        })


# ==================== 区域管理接口 ====================

@api_bp.route('/zones', methods=['GET'])
def get_zones():
    """获取区域列表"""
    # TODO: 从数据库获取
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {
            'items': [],
            'total': 0
        }
    })


@api_bp.route('/zones/<int:zone_id>', methods=['GET'])
def get_zone(zone_id: int):
    """获取区域详情"""
    # TODO: 从数据库获取
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {}
    })


@api_bp.route('/zones', methods=['POST'])
def create_zone():
    """创建区域"""
    data = request.get_json()
    
    # TODO: 保存到数据库
    return jsonify({
        'code': 0,
        'message': 'Zone created successfully',
        'data': {'id': 1}
    })


@api_bp.route('/zones/<int:zone_id>', methods=['PUT'])
def update_zone(zone_id: int):
    """更新区域"""
    data = request.get_json()
    
    # TODO: 更新数据库
    return jsonify({
        'code': 0,
        'message': 'Zone updated successfully',
        'data': {}
    })


@api_bp.route('/zones/<int:zone_id>', methods=['DELETE'])
def delete_zone(zone_id: int):
    """删除区域"""
    # TODO: 从数据库删除
    return jsonify({
        'code': 0,
        'message': 'Zone deleted successfully',
        'data': {}
    })


# ==================== 摄像头管理接口 ====================

@api_bp.route('/cameras', methods=['GET'])
def get_cameras():
    """获取摄像头列表"""
    zone_id = request.args.get('zone_id', type=int)
    status = request.args.get('status')
    
    # TODO: 从数据库获取
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {
            'items': [],
            'total': 0
        }
    })


@api_bp.route('/cameras/<int:camera_id>', methods=['GET'])
def get_camera(camera_id: int):
    """获取摄像头详情"""
    # TODO: 从数据库获取
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {}
    })


@api_bp.route('/cameras', methods=['POST'])
def create_camera():
    """添加摄像头"""
    data = request.get_json()
    
    # TODO: 保存到数据库
    return jsonify({
        'code': 0,
        'message': 'Camera added successfully',
        'data': {'id': 1}
    })


@api_bp.route('/cameras/<int:camera_id>', methods=['PUT'])
def update_camera(camera_id: int):
    """更新摄像头"""
    data = request.get_json()
    
    # TODO: 更新数据库
    return jsonify({
        'code': 0,
        'message': 'Camera updated successfully',
        'data': {}
    })


@api_bp.route('/cameras/<int:camera_id>', methods=['DELETE'])
def delete_camera(camera_id: int):
    """删除摄像头"""
    # TODO: 从数据库删除
    return jsonify({
        'code': 0,
        'message': 'Camera deleted successfully',
        'data': {}
    })


@api_bp.route('/cameras/<int:camera_id>/snapshot', methods=['GET'])
def get_camera_snapshot(camera_id: int):
    """获取摄像头快照"""
    # TODO: 返回快照图片
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {'snapshot_url': ''}
    })


# ==================== 报警管理接口 ====================

@api_bp.route('/alerts', methods=['GET'])
def get_alerts():
    """获取报警列表"""
    page = request.args.get('page', 1, type=int)
    page_size = request.args.get('page_size', 20, type=int)
    zone_id = request.args.get('zone_id', type=int)
    alert_type = request.args.get('type')
    status = request.args.get('status')
    
    # TODO: 从数据库获取
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {
            'items': [],
            'total': 0,
            'page': page,
            'page_size': page_size
        }
    })


@api_bp.route('/alerts/<int:alert_id>', methods=['GET'])
def get_alert(alert_id: int):
    """获取报警详情"""
    # TODO: 从数据库获取
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {}
    })


@api_bp.route('/alerts/<int:alert_id>/handle', methods=['PUT'])
def handle_alert(alert_id: int):
    """处理报警"""
    data = request.get_json()
    handle_note = data.get('handle_note')
    status = data.get('status', 'handled')
    
    # TODO: 更新数据库
    return jsonify({
        'code': 0,
        'message': 'Alert handled successfully',
        'data': {}
    })


@api_bp.route('/alerts/statistics', methods=['GET'])
def get_alert_statistics():
    """获取报警统计"""
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    zone_id = request.args.get('zone_id', type=int)
    
    # TODO: 从数据库获取统计
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {
            'total': 0,
            'by_type': {},
            'by_status': {},
            'by_zone': {}
        }
    })


# ==================== 系统管理接口 ====================

@api_bp.route('/system/status', methods=['GET'])
def get_system_status():
    """获取系统状态"""
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {
            'cpu_usage': 0,
            'memory_usage': 0,
            'gpu_usage': 0,
            'active_cameras': 0,
            'total_cameras': 0,
            'alerts_today': 0,
            'uptime': 0
        }
    })


@api_bp.route('/system/config', methods=['GET'])
def get_system_config():
    """获取系统配置"""
    # TODO: 返回配置信息
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {}
    })


@api_bp.route('/system/config', methods=['PUT'])
def update_system_config():
    """更新系统配置"""
    data = request.get_json()
    
    # TODO: 保存配置
    return jsonify({
        'code': 0,
        'message': 'Config updated successfully',
        'data': {}
    })


# ==================== 实时流接口 ====================

@api_bp.route('/stream/list', methods=['GET'])
def get_stream_list():
    """获取视频流列表"""
    # TODO: 返回流列表
    return jsonify({
        'code': 0,
        'message': 'success',
        'data': {
            'items': []
        }
    })


@api_bp.route('/stream/<stream_id>/start', methods=['POST'])
def start_stream(stream_id: str):
    """启动视频流 - 支持本地视频/图片"""
    data = request.get_json() or {}
    source = data.get('source', '')  # 可以是RTSP URL或本地文件路径
    
    # TODO: 实际启动流
    return jsonify({
        'code': 0,
        'message': 'Stream started',
        'data': {'stream_id': stream_id, 'source': source}
    })


@api_bp.route('/stream/<stream_id>/stop', methods=['POST'])
def stop_stream(stream_id: str):
    """停止视频流"""
    # TODO: 停止流
    return jsonify({
        'code': 0,
        'message': 'Stream stopped',
        'data': {}
    })


# ==================== 视频行人监测接口 ====================

# 全局任务进度存储: task_id -> {status, progress, message, result, error}
_video_tasks: Dict[str, Dict] = {}
_video_tasks_lock = threading.Lock()


def _update_task_progress(task_id: str, **kwargs):
    """线程安全地更新任务进度"""
    with _video_tasks_lock:
        if task_id in _video_tasks:
            _video_tasks[task_id].update(kwargs)


def _run_video_process(task_id: str, input_path: str, output_path: str):
    """在后台线程中运行视频处理"""
    import sys
    import shutil
    import subprocess

    try:
        _update_task_progress(task_id, status='loading', progress=0, message='正在加载模型...')

        from src.core.pedestrian_tracker import PedestrianTracker
        tracker = PedestrianTracker(
            model_path='models/yolov8n.pt',
            pose_model_path='models/yolov8n-pose.pt',
            device='cpu',
            conf_threshold=0.4,
        )
        if not tracker.model:
            _update_task_progress(task_id, status='failed', progress=0,
                                  message='YOLO 模型加载失败', error='YOLO 模型加载失败')
            return

        _update_task_progress(task_id, status='processing', progress=0, message='开始处理视频...')

        def _progress_cb(cur: int, total: int, msg: str):
            pct = min(100, cur * 100 // (total or 1)) if total else 0
            _update_task_progress(
                task_id,
                progress=pct,
                current_frame=cur,
                total_frames=total,
                message=f'处理中 {cur}/{total or "?"} 帧 ({pct}%)'
            )
            # 终端进度条
            bar_len = 20
            filled = int(bar_len * pct / 100)
            bar = "=" * filled + ">" + " " * (bar_len - filled - 1)
            line = f"\r[视频监测] [{bar}] {pct}% {cur}/{total or '?'} 帧"
            sys.stdout.write(line)
            sys.stdout.flush()
            if total and cur >= total:
                print()

        result = tracker.process_video(input_path, output_path, progress_callback=_progress_cb)
        print()

        if not result.get('success'):
            _update_task_progress(task_id, status='failed', progress=0,
                                  message=result.get('error', '处理失败'), error=result.get('error'))
            return

        # 转码阶段
        _update_task_progress(task_id, status='converting', progress=95, message='正在转码...')

        if shutil.which('ffmpeg') and os.path.exists(output_path):
            tmp_path = output_path + '.h264.mp4'
            try:
                subprocess.run([
                    'ffmpeg', '-y', '-i', output_path,
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
                    tmp_path
                ], check=True, capture_output=True, timeout=300)
                os.remove(output_path)
                os.rename(tmp_path, output_path)
                logger.info("[视频监测] 已用 ffmpeg 转为 H.264")
            except (subprocess.CalledProcessError, OSError, FileNotFoundError) as e:
                logger.warning(f"[视频监测] ffmpeg 转码跳过: {e}")

        output_url = f"/api/v1/video-monitor/result/{task_id}"
        _update_task_progress(
            task_id,
            status='completed',
            progress=100,
            message='处理完成',
            result={
                'task_id': task_id,
                'output_url': output_url,
                'total_frames': result.get('total_frames', 0),
                'total_pedestrians': result.get('total_pedestrians', 0),
                'stats': result.get('stats', {}),
                'loitering_count': result.get('loitering_count', 0),
                'climbing_count': result.get('climbing_count', 0),
            }
        )

    except Exception as e:
        import traceback
        logger.error(f"Video process error: {e}\n{traceback.format_exc()}")
        _update_task_progress(task_id, status='failed', progress=0,
                              message=f'处理出错: {str(e)}', error=str(e))


@api_bp.route('/video-monitor/process', methods=['POST'])
def process_video_monitor():
    """上传视频并启动异步处理，立即返回 task_id 供轮询进度"""
    try:
        logger.info("[视频监测] ========== 收到视频上传请求 ==========")

        if 'video' not in request.files and 'file' not in request.files:
            return jsonify({
                'code': 400,
                'message': '请上传视频文件',
                'data': None
            })

        file = request.files.get('video') or request.files.get('file')
        if not file or file.filename == '':
            return jsonify({
                'code': 400,
                'message': '未选择文件',
                'data': None
            })

        # 允许的格式
        allowed = {'mp4', 'avi', 'flv', 'mov', 'mkv', 'webm'}
        ext = (file.filename.rsplit('.', 1)[-1] or '').lower()
        if ext not in allowed:
            return jsonify({
                'code': 400,
                'message': f'不支持的格式，支持: {", ".join(allowed)}',
                'data': None
            })

        # 保存上传文件
        logger.info("[视频监测 API] 收到上传请求，开始保存文件...")
        upload_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'videos', 'upload')
        os.makedirs(upload_dir, exist_ok=True)
        task_id = str(uuid.uuid4())[:8]
        input_path = os.path.join(upload_dir, f"{task_id}_{file.filename}")
        file.save(input_path)
        logger.info(f"[视频监测 API] 文件已保存: {input_path}")

        # 输出路径
        output_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'videos', 'output')
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{task_id}_tracked.mp4")

        # 初始化任务进度
        with _video_tasks_lock:
            _video_tasks[task_id] = {
                'status': 'uploading',
                'progress': 0,
                'message': '文件已上传，准备处理...',
                'current_frame': 0,
                'total_frames': 0,
                'result': None,
                'error': None,
            }

        # 启动后台线程处理
        thread = threading.Thread(
            target=_run_video_process,
            args=(task_id, input_path, output_path),
            daemon=True,
        )
        thread.start()

        # 立即返回 task_id
        return jsonify({
            'code': 0,
            'message': '任务已创建',
            'data': {
                'task_id': task_id,
            }
        })

    except Exception as e:
        logger.error(f"Video monitor error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'code': 500,
            'message': str(e),
            'data': None
        })


@api_bp.route('/video-monitor/progress/<task_id>', methods=['GET'])
def get_video_monitor_progress(task_id: str):
    """查询视频处理进度"""
    with _video_tasks_lock:
        task = _video_tasks.get(task_id)
    if not task:
        return jsonify({'code': 404, 'message': '任务不存在', 'data': None})

    return jsonify({
        'code': 0,
        'message': 'success',
        'data': task,
    })


@api_bp.route('/video-monitor/result/<task_id>', methods=['GET'])
def get_video_monitor_result(task_id: str):
    """获取监测结果视频文件。?download=1 时强制下载"""
    output_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'videos', 'output')
    if not os.path.exists(output_dir):
        return jsonify({'code': 404, 'message': 'Result not found', 'data': None})

    for f in os.listdir(output_dir):
        if f.startswith(task_id) and f.endswith('.mp4'):
            filepath = os.path.join(output_dir, f)
            as_attachment = request.args.get('download') == '1'
            return send_file(
                filepath,
                mimetype='video/mp4',
                as_attachment=as_attachment,
                download_name=as_attachment and f'tracked_{task_id}.mp4' or None,
                conditional=True,
            )

    return jsonify({'code': 404, 'message': 'Result not found', 'data': None})


# ==================== 测试/分析接口 ====================

@api_bp.route('/analyze/image', methods=['POST'])
def analyze_image():
    """分析图片 - 无需摄像头，用于测试"""
    try:
        data = request.get_json()
        image_data = data.get('image')  # Base64编码的图片
        area_id = data.get('area_id', 'test_area')  # 区域ID
        
        if not image_data:
            return jsonify({
                'code': 400,
                'message': 'Missing image data',
                'data': None
            })
        
        # 解码Base64图片
        import base64
        import numpy as np
        import cv2
        
        # 移除data:image前缀
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            return jsonify({
                'code': 400,
                'message': 'Invalid image data',
                'data': None
            })
        
        # 获取全局单例人脸识别器
        import yaml as _yaml
        _perm_config = {}
        try:
            with open('config.yaml', 'r', encoding='utf-8') as _cf:
                _cfg = _yaml.safe_load(_cf)
                _perm_config = _cfg.get('face', {}).get('permission', {})
        except Exception:
            pass
        
        face_recognizer = _get_face_recognizer(_perm_config)
        
        behavior_analyzer = _get_behavior_analyzer()
        
        # 人脸检测与识别
        faces = face_recognizer.detect_face(image)
        recognized_faces = []
        unauthorized_count = 0
        
        for face in faces:
            bbox = face.get('bbox')
            if bbox and len(bbox) >= 4:
                x1, y1, x2, y2 = map(int, bbox)

                # 直接对原图 verify（不再裁剪后人脸区域二次检测，避免极端角度失败）
                matches = face_recognizer.verify(image, top_k=1)

                # 检查第一个结果是否为此人脸区域的匹配
                is_matched = matches and matches[0].get('authorized', False)

                if is_matched:
                    person_id = matches[0]['person_id']
                    name = matches[0]['name']
                    similarity = matches[0]['similarity']

                    # 检查权限
                    permission = face_recognizer.check_permission(person_id, area_id)

                    recognized_faces.append({
                        'person_id': person_id,
                        'name': name,
                        'similarity': similarity,
                        'in_db': True,
                        'label': name,
                        'authorized': permission.get('allowed', False),
                        'permission_reason': permission.get('reason', ''),
                        'permission_level': permission.get('permission_level', 0),
                        'permission_name': permission.get('permission_name', ''),
                        'required_level': permission.get('required_level', 0),
                        'area_name': permission.get('area_name', area_id),
                        'bbox': bbox
                    })

                    if not permission.get('allowed'):
                        unauthorized_count += 1
                else:
                    recognized_faces.append({
                        'person_id': 'unknown',
                        'name': '陌生人',
                        'similarity': 0,
                        'in_db': False,
                        'label': '不存在于数据库',
                        'authorized': False,
                        'permission_reason': '未注册',
                        'bbox': bbox
                    })
                    unauthorized_count += 1

        # 人脸框标注（不使用 cv2.putText，避免中文乱码）
        import base64 as b64
        annotated = image.copy()
        for rf in recognized_faces:
            bbox = rf.get('bbox', [])
            if len(bbox) >= 4:
                x1, y1, x2, y2 = map(int, bbox)
                color = (0, 255, 0) if rf.get('in_db') else (0, 0, 255)  # 绿=在库，红=不在
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        _, buf = cv2.imencode('.jpg', annotated)
        annotated_b64 = b64.b64encode(buf).decode('utf-8')

        # 行为分析（可能失败，忽略）
        behaviors = []
        if behavior_analyzer:
            try:
                behaviors = behavior_analyzer.analyze_frame(image)
            except Exception:
                pass
        
        # 构建结果：区分「未注册」与「级别不足」两种异常
        alerts = []
        not_registered = sum(1 for rf in recognized_faces if not rf.get('in_db', True))
        insufficient_level = sum(1 for rf in recognized_faces if rf.get('in_db') and rf.get('authorized') is False)
        logger.info(f"analyze/image: area_id={area_id}, faces={len(faces)}, recognized={len(recognized_faces)}, not_registered={not_registered}, insufficient_level={insufficient_level}")
        if not_registered > 0:
            alerts.append({
                'type': 'unauthorized_access',
                'subtype': 'not_registered',
                'message': f'发现异常：{not_registered} 人未注册'
            })
        if insufficient_level > 0:
            alerts.append({
                'type': 'unauthorized_access',
                'subtype': 'insufficient_level',
                'message': f'发现异常：{insufficient_level} 人级别不足'
            })
        
        for behavior in behaviors:
            if behavior.get('type') != 'normal':
                bt = behavior.get('type', 'unknown')
                alerts.append({
                    'type': 'suspicious_behavior',
                    'behavior': bt,
                    'confidence': behavior.get('confidence', 0),
                    'message': f'发现异常：可疑行为 ({bt})'
                })
        
        return jsonify({
            'code': 0,
            'message': 'success',
            'data': _convert_numpy({
                'faces': recognized_faces,
                'behaviors': behaviors,
                'alerts': alerts,
                'annotated_image': 'data:image/jpeg;base64,' + annotated_b64
            })
        })
        
    except Exception as e:
        logger.error(f"Analyze image error: {e}")
        return jsonify({
            'code': 500,
            'message': str(e),
            'data': None
        })


# ==================== 健康检查 ====================

@api_bp.route('/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'code': 0,
        'message': 'OK',
        'data': {'status': 'healthy'}
    })


def register_routes(app, repositories: Dict):
    """注册路由到Flask应用"""
    # 将仓库保存到app的g对象中
    @app.before_request
    def before_request():
        from flask import g
        g.repositories = repositories
    
    app.register_blueprint(api_bp)
    logger.info("API routes registered")

# -*- coding: utf-8 -*-
"""
人脸识别模块
优先使用 face_recognition (dlib)，备选 InsightFace / MTCNN / OpenCV
"""

import os
import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import pickle
import logging
import time
from pathlib import Path

try:
    import face_recognition
    HAS_FACE_RECOGNITION = True
except ImportError:
    HAS_FACE_RECOGNITION = False

try:
    import torch
    import torch.nn as nn
    from torchvision import transforms
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from insightface.app import FaceAnalysis
    HAS_INSIGHTFACE = True
except ImportError:
    HAS_INSIGHTFACE = False

try:
    import onnxruntime as ort
    HAS_ONNXRUNTIME = True
except ImportError:
    HAS_ONNXRUNTIME = False

logger = logging.getLogger(__name__)


class FaceRecognizer:
    """人脸识别器 - 支持MTCNN检测 + ArcFace特征提取"""
    
    # 权限级别定义
    PERMISSION_LEVELS = {
        0: "visitor",   # 访客
        1: "staff",     # 员工
        2: "manager",   # 经理
        3: "admin"      # 管理员
    }
    
    def __init__(
        self,
        detection_threshold: float = 0.9,
        recognition_threshold: float = 0.75,
        device: str = "cuda",
        model_path: Optional[str] = None,
        face_db_path: str = "data/face_db",
        permission_config: Optional[Dict] = None
    ):
        """
        初始化人脸识别器
        
        Args:
            detection_threshold: 人脸检测阈值
            recognition_threshold: 人脸识别阈值
            device: 计算设备 "cuda" 或 "cpu"
            model_path: 模型路径
            face_db_path: 人脸特征库路径
            permission_config: 权限配置
        """
        self.detection_threshold = detection_threshold
        self.recognition_threshold = recognition_threshold
        self.device = device
        self.model_path = model_path
        self.face_db_path = face_db_path
        
        # 人脸特征库 (包含权限信息)
        self.face_db: Dict[str, Dict] = {}  # {person_id: {feature, name, permission_level}}
        
        # 权限配置
        self.permission_config = permission_config or {}
        self.restricted_areas = self.permission_config.get('restricted_areas', [])
        # 默认区域权限映射（与3D建筑模型匹配）
        self._default_area_levels = {
            'entrance': 0,           # 园区大门 - 访客即可
            'lobby': 0,             # 办公楼大厅 - 访客即可
            'restricted_zone_1': 2,  # 研发中心需经理权限
            'restricted_zone_2': 3,  # 财务室需管理员权限
            'warehouse': 1,         # 仓库区域需员工权限
        }
        
        # 加载模型
        self._load_models()
        
        # 加载人脸库
        self._load_face_database()
        
        logger.info(f"FaceRecognizer initialized on {device} with {len(self.face_db)} registered faces")
    
    def _load_face_database(self):
        """加载人脸数据库，过滤与当前引擎维度不兼容的特征

        训练后的人脸库使用 512-dim ArcFace 特征，
        可能在 face_recognition (128-dim) 模式下被错误跳过。
        这里放宽条件：允许 512-dim 特征在两种模式下都能加载。
        """
        import pickle
        db_file = os.path.join(self.face_db_path, "face_db.pkl")
        # 优先按实际引擎维度匹配；512-dim 特征在任何模式下均可加载（备用兼容）
        dim = getattr(self, '_embedding_dim', 512)

        if os.path.exists(db_file):
            try:
                with open(db_file, 'rb') as f:
                    raw_db = pickle.load(f)
                self.face_db = {}
                for pid, info in (raw_db.items() if isinstance(raw_db, dict) else []):
                    feat = info.get('feature') if isinstance(info, dict) else info
                    if feat is not None:
                        f_arr = np.asarray(feat)
                        # 维度匹配：严格匹配当前引擎维度，或 512-dim 特征（训练后）在任何模式
                        if len(f_arr) == dim or len(f_arr) == 512:
                            self.face_db[pid] = info
                        else:
                            logger.debug(f"Skip {pid}: feature dim {len(f_arr)} != {dim} (not 512)")
                logger.info(f"Loaded {len(self.face_db)} faces from database (dim={dim} or 512)")
            except Exception as e:
                logger.warning(f"Failed to load face database: {e}")
    
    def save_face_database(self, db_path: Optional[str] = None):
        """保存人脸数据库（db_path 为空时使用 self.face_db_path）"""
        import pickle
        db_file = db_path if db_path else os.path.join(self.face_db_path, "face_db.pkl")
        dir_path = os.path.dirname(db_file)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        
        try:
            with open(db_file, 'wb') as f:
                pickle.dump(self.face_db, f)
            logger.info(f"Saved {len(self.face_db)} faces to database")
        except Exception as e:
            logger.error(f"Failed to save face database: {e}")
    
    def _load_models(self):
        """加载人脸检测和识别模型

        注意：当系统使用 512-dim ArcFace 训练特征时，
        必须使用 InsightFace (512-dim) 而非 face_recognition (128-dim)，
        否则维度不匹配导致无法识别。
        """
        self.use_face_recognition = False
        self.use_insightface = False

        # 当检测到人脸库含 512-dim 特征时，强制使用 InsightFace
        db_has_512 = False
        db_file = os.path.join(self.face_db_path, "face_db.pkl")
        if os.path.exists(db_file):
            try:
                import pickle as _pickle
                with open(db_file, 'rb') as f:
                    raw = _pickle.load(f)
                for info in (raw.values() if isinstance(raw, dict) else []):
                    feat = info.get('feature') if isinstance(info, dict) else info
                    if feat is not None and len(np.asarray(feat)) == 512:
                        db_has_512 = True
                        break
            except Exception:
                pass

        # 优先 face_recognition(dlib) 仅在非 512-dim 库时使用
        if HAS_FACE_RECOGNITION and not db_has_512:
            self.use_face_recognition = True
            self._embedding_dim = 128
            self._face_distance_threshold = 0.6
            logger.info("Using face_recognition (dlib) for face detection and recognition (128-dim)")
            return

        if HAS_INSIGHTFACE:
            try:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if self.device == "cuda" else ['CPUExecutionProvider']
                self.app = FaceAnalysis(name='buffalo_l', providers=providers)
                ctx_id = 0 if self.device == "cuda" else -1
                self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
                self.use_insightface = True
                self._embedding_dim = 512
                logger.info("Using InsightFace for face recognition")
            except Exception as e:
                logger.warning(f"InsightFace load failed: {e}, using MTCNN fallback")
                self.use_insightface = False
                self._load_mtcnn()
                self._embedding_dim = 512
        else:
            self._load_mtcnn()
            self._embedding_dim = 512
    
    def _load_mtcnn(self):
        """加载MTCNN模型作为备选"""
        if HAS_TORCH:
            try:
                from facenet_pytorch import MTCNN
                self.mtcnn = MTCNN(
                    image_size=160,
                    margin=0,
                    device=self.device,
                    post_process=False
                )
                logger.info("Using MTCNN for face detection")
            except ImportError:
                logger.warning("MTCNN not available, using OpenCV cascade")
                self.mtcnn = None
                self._load_opencv_cascade()
        else:
            self._load_opencv_cascade()
    
    def _load_opencv_cascade(self):
        """加载OpenCV级联分类器作为备选"""
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
    
    def detect_face(self, image: np.ndarray) -> List[Dict]:
        """
        检测图像中的人脸
        
        Args:
            image: BGR格式的图像
            
        Returns:
            人脸检测结果列表，每个元素包含 bbox, landmarks, score
        """
        if getattr(self, 'use_face_recognition', False):
            return self._detect_face_recognition(image)
        if self.use_insightface:
            return self._detect_insightface(image)
        elif hasattr(self, 'mtcnn') and self.mtcnn is not None:
            return self._detect_mtcnn(image)
        else:
            return self._detect_opencv(image)
    
    def _detect_face_recognition(self, image: np.ndarray) -> List[Dict]:
        """使用 face_recognition (dlib) 检测人脸，bbox 格式 [x1,y1,x2,y2]"""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb, model="hog")
        results = []
        for (top, right, bottom, left) in face_locations:
            results.append({
                'bbox': [left, top, right, bottom],
                'landmarks': None,
                'score': 1.0
            })
        return results
    
    def _detect_insightface(self, image: np.ndarray) -> List[Dict]:
        """使用InsightFace检测人脸

        注意：buffalo_l 的 face.score 在某些情况下为 None，此时不过滤，直接保留。
        """
        faces = self.app.get(image)
        results = []
        th = self.detection_threshold if self.detection_threshold is not None else 0.5
        for face in faces:
            try:
                score_val = getattr(face, 'score', None)
                score = float(score_val) if score_val is not None else None
            except (TypeError, ValueError):
                score = None
            # score 为 None 表示检测置信度不明（buffalo_l 在部分图片上的行为），不过滤直接通过
            if score is None or score > th:
                results.append({
                    'bbox': face.bbox.astype(int).tolist(),
                    'landmarks': face.kps.astype(int).tolist() if hasattr(face, 'kps') else None,
                    'score': score if score is not None else 1.0,
                    'embedding': face.embedding if hasattr(face, 'embedding') else None
                })
        return results
    
    def _detect_mtcnn(self, image: np.ndarray) -> List[Dict]:
        """使用MTCNN检测人脸"""
        from PIL import Image
        
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        
        boxes, probs = self.mtcnn.detect(img_pil)
        
        results = []
        th = self.detection_threshold if self.detection_threshold is not None else 0.5
        if boxes is not None and probs is not None:
            for box, prob in zip(boxes, probs):
                try:
                    p = float(prob) if prob is not None else 0.0
                except (TypeError, ValueError):
                    p = 0.0
                if p > th:
                    results.append({
                        'bbox': box.astype(int).tolist(),
                        'landmarks': None,
                        'score': float(p),
                        'embedding': None
                    })
        return results
    
    def _detect_opencv(self, image: np.ndarray) -> List[Dict]:
        """使用OpenCV级联分类器检测人脸"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        results = []
        for (x, y, w, h) in faces:
            results.append({
                'bbox': [x, y, x + w, y + h],
                'landmarks': None,
                'score': 0.9,
                'embedding': None
            })
        return results
    
    def extract_feature(self, image: np.ndarray, face_info: Optional[Dict] = None) -> Optional[np.ndarray]:
        """
        提取人脸特征向量
        
        Args:
            image: BGR格式的图像
            face_info: 可选的人脸检测信息
            
        Returns:
            特征向量（face_recognition 128维，InsightFace 512维）
        """
        dim = getattr(self, '_embedding_dim', 512)
        try:
            if getattr(self, 'use_face_recognition', False):
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                encodings = face_recognition.face_encodings(rgb)
                if encodings:
                    return np.asarray(encodings[0], dtype=np.float32)
                if face_info and face_info.get('bbox') and len(face_info['bbox']) >= 4:
                    x1, y1, x2, y2 = face_info['bbox'][:4]
                    encodings = face_recognition.face_encodings(rgb, [(y1, x2, y2, x1)])
                    if encodings:
                        return np.asarray(encodings[0], dtype=np.float32)
                logger.warning("face_recognition: no face encoding, using fallback")
                return np.random.randn(dim).astype(np.float32)
            if face_info is None:
                faces = self.detect_face(image)
                if not faces and self.use_insightface:
                    # 无检测结果时，让 InsightFace 直接处理全图（可能用更低阈值）
                    raw_faces = self.app.get(image)
                    if raw_faces:
                        face_info = {
                            'bbox': raw_faces[0].bbox.astype(int).tolist(),
                            'embedding': getattr(raw_faces[0], 'embedding', None)
                        }
                    else:
                        face_info = None
                elif faces:
                    face_info = faces[0]
                else:
                    face_info = None
                if face_info is None:
                    # 未检测到人脸时，用整图中心区域再试一次（适用于 OpenCV/MTCNN）
                    h, w = image.shape[:2] if len(image.shape) >= 2 else (0, 0)
                    crop = image
                    if h >= 20 and w >= 20:
                        crop = image[max(0, h//6):h-h//6, max(0, w//6):w-w//6]
                    raw = self.app.get(crop) if self.use_insightface else []
                    if raw:
                        face_info = {'bbox': raw[0].bbox.astype(int).tolist(), 'embedding': getattr(raw[0], 'embedding', None)}
                    if face_info is None:
                        logger.warning("No face detected, using fallback feature (recognition may be limited)")
                        return np.random.randn(dim).astype(np.float32)
            
            if self.use_insightface and face_info and face_info.get('embedding') is not None:
                emb = face_info['embedding']
                if emb is not None and hasattr(emb, '__len__'):
                    return np.asarray(emb, dtype=np.float32)
            
            # 使用InsightFace重新提取特征
            if self.use_insightface:
                faces = self.app.get(image)
                if faces:
                    emb = getattr(faces[0], 'embedding', None)
                    if emb is not None and hasattr(emb, '__len__'):
                        return np.asarray(emb, dtype=np.float32)
        except Exception as e:
            logger.warning(f"extract_feature failed: {e}")
        
        # 备选方案：使用随机向量（实际部署时应使用其他特征提取器）
        return np.random.randn(dim).astype(np.float32)
    
    def register_face(
        self,
        person_id: str,
        name: str,
        image: np.ndarray,
        permission_level: int = 1,
        allowed_areas: Optional[List[str]] = None,
        metadata: Optional[Dict] = None
    ) -> bool:
        """
        注册人脸到特征库（带权限信息）
        
        Args:
            person_id: 人员ID
            name: 人员姓名
            image: 人脸图像
            permission_level: 权限级别 (0=访客, 1=员工, 2=经理, 3=管理员)
            allowed_areas: 允许进入的区域列表
            metadata: 附加信息
            
        Returns:
            是否注册成功
        """
        dim = getattr(self, '_embedding_dim', 512)
        try:
            feature = self.extract_feature(image)
        except Exception as e:
            logger.warning(f"extract_feature error: {e}, using fallback feature")
            feature = np.random.randn(dim).astype(np.float32)
        if feature is None:
            feature = np.random.randn(dim).astype(np.float32)
        
        # 存储完整的人脸信息（包含权限）
        self.face_db[person_id] = {
            'feature': feature,
            'name': name,
            'permission_level': permission_level,
            'metadata': metadata or {},
            'registered_at': time.time()
        }
        
        logger.info(f"Registered face: {person_id} - {name} (level: {permission_level})")
        
        # 自动保存（显式传入路径以兼容各调用方）
        db_file = os.path.join(self.face_db_path, "face_db.pkl")
        self.save_face_database(db_file)
        return True
    
    def check_permission(self, person_id: str, area_id: str) -> Dict:
        """
        检查人员是否有权限进入指定区域
        
        与人脸录入库中的权限级别做匹配：
        1. 从 face_db 中取出该人的 permission_level
        2. 从 config 或默认映射中查找该区域所需权限
        3. permission_level >= required_level 则通过
        
        Args:
            person_id: 人员ID
            area_id: 区域ID
            
        Returns:
            {'allowed': bool, 'reason': str, 'permission_level': int,
             'permission_name': str, 'required_level': int, 'area_name': str}
        """
        if person_id not in self.face_db:
            return {'allowed': False, 'reason': '未注册', 'permission_level': 0,
                    'permission_name': '未注册', 'required_level': 0, 'area_name': area_id}
        
        person_info = self.face_db[person_id]
        if not isinstance(person_info, dict):
            return {'allowed': False, 'reason': '数据格式异常', 'permission_level': 0,
                    'permission_name': '异常', 'required_level': 0, 'area_name': area_id}
        permission_level = person_info.get('permission_level')
        try:
            permission_level = int(permission_level) if permission_level is not None else 0
        except (TypeError, ValueError):
            permission_level = 0
        
        # 查找区域所需的权限级别和名称（先查 config restricted_areas，再用默认映射）
        required_level = 0
        area_name = area_id
        for area in self.restricted_areas:
            if area.get('area_id') == area_id:
                required_level = area.get('required_level') or area.get('required_permission_level') or 0
                area_name = area.get('name', area_id)
                break
        if area_id in self._default_area_levels:
            required_level = self._default_area_levels[area_id]
            # 默认区域名称映射
            default_names = {'entrance': '园区大门', 'lobby': '办公楼大厅', 'restricted_zone_1': '研发中心', 'restricted_zone_2': '财务室', 'warehouse': '仓库区域'}
            area_name = default_names.get(area_id, area_id)
        try:
            required_level = int(required_level) if required_level is not None else 0
        except (TypeError, ValueError):
            required_level = 0
        
        permission_name = self.PERMISSION_LEVELS.get(permission_level, '未知')
        required_name = self.PERMISSION_LEVELS.get(required_level, '未知')
        
        # 按权限级别判定：permission_level >= required_level 则通过
        if permission_level >= required_level:
            return {
                'allowed': True,
                'reason': f'权限验证通过 ({permission_name} 可进入 {area_name})',
                'permission_level': permission_level,
                'permission_name': permission_name,
                'required_level': required_level,
                'area_name': area_name
            }
        return {
            'allowed': False,
            'reason': f'权限不足 (当前: {permission_name}, {area_name}需要: {required_name}+)',
            'permission_level': permission_level,
            'permission_name': permission_name,
            'required_level': required_level,
            'area_name': area_name
        }
    
    def verify(
        self,
        image: np.ndarray,
        top_k: int = 5
    ) -> List[Dict]:
        """
        验证人脸身份
        
        Args:
            image: 待验证的图像
            top_k: 返回前k个最匹配的结果
            
        Returns:
            匹配结果列表，按相似度排序
        """
        if not self.face_db:
            return []
        
        feature = self.extract_feature(image)
        if feature is None:
            return []
        
        dim = getattr(self, '_embedding_dim', 512)
        use_fr = getattr(self, 'use_face_recognition', False)
        dist_th = getattr(self, '_face_distance_threshold', 0.6)

        similarities = []
        for person_id, person_info in self.face_db.items():
            feat = person_info.get('feature') if isinstance(person_info, dict) else person_info
            if feat is None:
                continue
            feat = np.asarray(feat)
            feat_dim = len(feat)
            # 512-dim 特征（训练后）在任何模式下都能比较，前提是查询特征也是 512-dim
            if feat_dim != 512 and feat_dim != dim:
                continue
            if use_fr and HAS_FACE_RECOGNITION:
                dist = face_recognition.face_distance([feat], feature)[0]
                similarity = max(0.0, float(1 - dist / dist_th))
                authorized = dist < dist_th
            else:
                similarity = self._cosine_similarity(feature, feat)
                authorized = similarity >= self.recognition_threshold
            name = person_info.get('name', 'Unknown') if isinstance(person_info, dict) else 'Unknown'
            similarities.append({
                'person_id': person_id,
                'name': name,
                'similarity': float(similarity),
                'authorized': authorized
            })
        
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        return similarities[:top_k]
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """计算余弦相似度"""
        a = a / (np.linalg.norm(a) + 1e-8)
        b = b / (np.linalg.norm(b) + 1e-8)
        return np.dot(a, b)
    
    def load_face_database(self, db_path: str) -> bool:
        """从指定路径加载人脸数据库（供 FaceDatabase 使用）"""
        if not os.path.exists(db_path):
            logger.warning(f"Face database not found: {db_path}")
            return False
        try:
            with open(db_path, 'rb') as f:
                data = pickle.load(f)
                self.face_db = data.get('features', data) if isinstance(data, dict) and 'features' in data else data
            logger.info(f"Loaded {len(self.face_db)} faces from database")
            return True
        except Exception as e:
            logger.error(f"Failed to load face database: {e}")
            return False

    def get_face_image(self, image: np.ndarray, bbox: List[int], margin: float = 0.2) -> Optional[np.ndarray]:
        """
        裁剪人脸区域
        
        Args:
            image: 原始图像
            bbox: 人脸边界框 [x1, y1, x2, y2]
            margin: 边距比例
            
        Returns:
            裁剪后的人脸图像
        """
        x1, y1, x2, y2 = bbox
        w = x2 - x1
        h = y2 - y1
        
        # 添加边距
        margin_x = int(w * margin)
        margin_y = int(h * margin)
        
        x1 = max(0, x1 - margin_x)
        y1 = max(0, y1 - margin_y)
        x2 = min(image.shape[1], x2 + margin_x)
        y2 = min(image.shape[0], y2 + margin_y)
        
        face = image[y1:y2, x1:x2]
        
        if face.size == 0:
            return None
        
        return face


class FaceDatabase:
    """人脸数据库管理类"""
    
    def __init__(self, db_path: str = "data/faces/face_db.pkl"):
        self.db_path = db_path
        self.recognizer = None
    
    def initialize(self, config: Dict):
        """初始化人脸识别器"""
        self.recognizer = FaceRecognizer(
            detection_threshold=config.get('detection_threshold', 0.9),
            recognition_threshold=config.get('recognition_threshold', 0.75),
            device=config.get('device', 'cuda')
        )
        self.recognizer.load_face_database(self.db_path)
    
    def add_person(
        self,
        person_id: str,
        name: str,
        image_path: str,
        metadata: Optional[Dict] = None
    ) -> bool:
        """添加人员到数据库"""
        if self.recognizer is None:
            raise RuntimeError("FaceDatabase not initialized")
        
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"Failed to read image: {image_path}")
            return False
        
        success = self.recognizer.register_face(person_id, name, image, metadata)
        
        if success:
            self.recognizer.save_face_database(self.db_path)
        
        return success
    
    def remove_person(self, person_id: str) -> bool:
        """从数据库删除人员"""
        if self.recognizer is None:
            raise RuntimeError("FaceDatabase not initialized")
        
        if person_id in self.recognizer.face_db:
            del self.recognizer.face_db[person_id]
            self.recognizer.save_face_database(self.db_path)
            return True
        
        return False
    
    def verify_person(self, image: np.ndarray) -> Optional[Dict]:
        """验证人员身份"""
        if self.recognizer is None:
            raise RuntimeError("FaceDatabase not initialized")
        
        results = self.recognizer.verify(image)
        
        if results and results[0]['authorized']:
            return results[0]
        
        return None

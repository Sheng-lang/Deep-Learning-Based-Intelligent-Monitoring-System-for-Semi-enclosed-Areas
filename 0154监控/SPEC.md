# 基于深度学习的半封闭区域智能监控系统

## 1. 项目概述

### 项目名称
SmartAreaMonitor - 半封闭区域智能监控系统

### 项目类型
深度学习视频监控系统 (Python + MySQL + YOLO)

### 核心功能
针对半封闭区域的智能视频监控,实现人脸识别、权限验证、可疑行为检测和实时报警

### 目标用户
园区管理者、安保人员、物业管理人员

---

## 2. 技术架构

### 技术栈
- **后端**: Python 3.10+, Flask/FastAPI
- **数据库**: MySQL 8.0
- **深度学习**: PyTorch, TensorRT
- **目标检测**: YOLOv8
- **人脸识别**: MTCNN + ArcFace
- **行为识别**: LSTM + OpenPose
- **前端**: Vue3 + Element Plus
- **边缘部署**: ONNX, TensorRT, 模型量化

### 系统架构图
```
┌─────────────────────────────────────────────────────────────┐
│                      监控Web界面 (Vue3)                      │
├─────────────────────────────────────────────────────────────┤
│                      API网关 (Flask)                         │
├─────────────────┬─────────────────┬─────────────────────────┤
│   人脸识别模块   │  目标检测模块   │    行为识别模块          │
│ (MTCNN+ArcFace) │   (YOLOv8)      │    (LSTM)               │
├─────────────────┴─────────────────┴─────────────────────────┤
│                      视频流处理层                            │
│                   (OpenCV + RTSP)                           │
├─────────────────────────────────────────────────────────────┤
│                      数据库层 (MySQL)                        │
│        (人员库 | 权限管理 | 报警记录 | 监控配置)              │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. 功能模块规格

### 3.1 数据收集与预处理模块

#### 功能
- 公开数据集下载与整理
- 自制数据集标注工具
- 数据增强 pipeline

#### 数据集配置
```yaml
datasets:
  face:
    - name: "300-W"
      url: "https://ibug.doc.ic.ac.uk/resources/300-W"
      size: "135MB"
    - name: "UTKFace"
      url: "https://susanqq.github.io/UTKFace/"
      size: "200MB"
    - name: "WFLW"
      url: "https://wywu.github.io/projects/LAB/WFLW.html"
      size: "350MB"
    - name: "FDDB"
      url: "http://vis-www.cs.umass.edu/fddb/"
      size: "500MB"
  
  behavior:
    - name: "UCF-Crime"
      url: "https://www.crcv.ucf.edu/projects/real-world/"
    - name: "Shanghai Tech"
      url: "https://hangzhounips.org/"
```

### 3.2 人脸识别模块

#### 技术方案
- **人脸检测**: MTCNN (Multi-task Cascaded Convolutional Networks)
- **特征提取**: ArcFace (Additive Angular Margin Loss)
- **特征匹配**: 余弦相似度 + KNN

#### 性能指标
- 人脸检测准确率: ≥95%
- 权限鉴别准确率: ≥98%
- 检测延迟: <100ms

#### 核心类
```python
class FaceRecognizer:
    - detect_face()          # MTCNN人脸检测
    - extract_feature()      # ArcFace特征提取
    - verify()               # 特征比对
    - register_face()        # 注册人脸到库
```

### 3.3 目标检测与行为识别模块

#### 技术方案
- **目标检测**: YOLOv8 (支持人数统计、物品遗留)
- **行为识别**: LSTM时序网络
- **关键点检测**: OpenPose

#### 可疑行为类型
1. **攀爬行为**: 检测人体姿态异常,跨越围栏
2. **徘徊行为**: 区域内长时间游荡 (>阈值时间)
3. **遗留物品**: 静止物体检测 + 离开检测
4. **未授权闯入**: 人脸识别失败 + 区域入侵

#### 性能指标
- 行为识别准确率: ≥85%
- 实时监测延迟: <1秒

#### 核心类
```python
class BehaviorAnalyzer:
    - detect_person()        # YOLOv8人体检测
    - detect_pose()          # 姿态估计
    - detect_loitering()    # 徘徊检测
    - detect_climbing()     # 攀爬检测
    - detect_abandoned()    # 遗留物品检测
    - analyze_trajectory()  # 轨迹分析
```

### 3.4 智能监控系统后端

#### 核心功能
- 多路视频流接入 (RTSP/WebSocket)
- 敏感区域划定 (ROI配置)
- 权限分级管理
- 报警记录查询
- 实时消息推送

#### API接口
```yaml
/api/v1:
  /camera:
    - GET    /list              # 获取摄像头列表
    - POST   /add               # 添加摄像头
    - DELETE /{id}              # 删除摄像头
    - PUT    /{id}/config       # 配置摄像头
  
  /zone:
    - GET    /list              # 获取监控区域
    - POST   /add               # 添加区域
    - PUT    /{id}              # 更新区域配置
  
  /person:
    - GET    /list              # 获取人员列表
    - POST   /register          # 注册人员
    - DELETE /{id}              # 删除人员
    - PUT    /{id}/permission   # 修改权限
  
  /alert:
    - GET    /list              # 报警记录查询
    - GET    /stats             # 统计信息
    - PUT    /{id}/handle       # 处理报警
  
  /stream:
    - WS     /live              # 实时视频流
```

### 3.5 报警与通知模块

#### 报警类型
1. **未授权闯入**: 声光报警 + 短信通知
2. **可疑行为**: 声光预警 + 推送通知
3. **设备异常**: 邮件通知

#### 通知方式
- 声音: 警报声
- 灯光: 红色警示灯
- 短信: Twilio/阿里云短信
- 推送: WebSocket实时推送

### 3.6 数据库设计

#### 核心表结构
```sql
-- 人员表
CREATE TABLE persons (
    id INT PRIMARY KEY AUTO_INCREMENT,
    name VARCHAR(100) NOT NULL,
    face_encoding BLOB,
    permission_level ENUM('admin', 'staff', 'visitor', 'unauthorized'),
    phone VARCHAR(20),
    email VARCHAR(100),
    photo_path VARCHAR(255),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);

-- 监控区域表
CREATE TABLE zones (
    id INT PRIMARY KEY AUTO_INCREMENT,
    name VARCHAR(100) NOT NULL,
    description TEXT,
    roi_coords JSON,
    alert_enabled BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 摄像头表
CREATE TABLE cameras (
    id INT PRIMARY KEY AUTO_INCREMENT,
    name VARCHAR(100) NOT NULL,
    rtsp_url VARCHAR(500),
    zone_id INT,
    status ENUM('online', 'offline', 'error') DEFAULT 'offline',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (zone_id) REFERENCES zones(id)
);

-- 报警记录表
CREATE TABLE alerts (
    id INT PRIMARY KEY AUTO_INCREMENT,
    camera_id INT,
    zone_id INT,
    alert_type ENUM('intrusion', 'loitering', 'climbing', 'abandoned', 'unauthorized'),
    confidence FLOAT,
    snapshot_path VARCHAR(255),
    video_clip_path VARCHAR(255),
    status ENUM('pending', 'handled', 'false_positive') DEFAULT 'pending',
    handled_by INT,
    handled_at TIMESTAMP,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (camera_id) REFERENCES cameras(id),
    FOREIGN KEY (zone_id) REFERENCES zones(id)
);

-- 系统日志表
CREATE TABLE system_logs (
    id INT PRIMARY KEY AUTO_INCREMENT,
    level ENUM('INFO', 'WARNING', 'ERROR', 'CRITICAL'),
    module VARCHAR(50),
    message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

---

## 4. 性能指标

| 指标 | 目标值 | 说明 |
|------|--------|------|
| 人脸识别准确率 | ≥95% | 1:N匹配 |
| 权限鉴别准确率 | ≥98% | 授权/未授权 |
| 行为识别准确率 | ≥85% | 可疑行为检测 |
| 实时监测延迟 | <1秒 | 端到端延迟 |
| 并发监控路数 | ≥16路 | 1080P |
| 存储容量 | 30天 | 报警录像 |

---

## 5. 成本分析

### 硬件成本
- 边缘网关: ¥3000-5000/台
- 摄像头: ¥500-2000/台
- 存储设备: ¥2000-5000

### 软件成本
- 开源框架: 免费
- 云服务: 按需付费
- 商业授权: 可选

### 合规考虑
- 个人信息保护法 (PIPL)
- GDPR (如涉及欧盟)
- 视频存储加密
- 访问权限控制

---

## 6. 部署架构

### 开发环境
```yaml
python: 3.10+
CUDA: 11.8+
cuDNN: 8.6+
```

### 边缘部署
- 模型格式: ONNX / TensorRT
- 优化技术: 模型剪枝、量化、蒸馏
- 设备: NVIDIA Jetson / 园区边缘网关

---

## 7. 项目结构

```
0154监控/
├── config/                 # 配置文件
│   ├── config.yaml
│   ├── database.yaml
│   └── model_config.yaml
├── data/                   # 数据目录
│   ├── datasets/           # 数据集
│   ├── faces/             # 人脸库
│   ├── videos/            # 视频存储
│   └── snapshots/         # 告警截图
├── models/                 # 模型文件
│   ├── yolov8/
│   ├── mtcnn/
│   └── arcface/
├── src/                    # 源代码
│   ├── core/              # 核心模块
│   │   ├── __init__.py
│   │   ├── face_recognizer.py
│   │   ├── behavior_analyzer.py
│   │   ├── video_processor.py
│   │   └── alert_manager.py
│   ├── api/               # API服务
│   │   ├── __init__.py
│   │   ├── routes.py
│   │   └── schemas.py
│   ├── db/                # 数据库
│   │   ├── __init__.py
│   │   ├── models.py
│   │   └── migrations/
│   ├── utils/             # 工具
│   │   ├── __init__.py
│   │   ├── logger.py
│   │   └── helpers.py
│   └── web/               # 前端
├── tests/                  # 测试
├── scripts/               # 脚本
│   ├── download_datasets.py
│   ├── train_model.py
│   └── export_model.py
├── requirements.txt
├── README.md
└── SPEC.md
```

# 半封闭空间监控系统 - 项目分析报告

## 一、项目结构概览

```
0154监控/
├── config.yaml              # 主配置文件
├── main.py                  # 程序入口
├── requirements.txt         # Python 依赖
├── README.md                # 项目说明
├── TEST_GUIDE.md            # 测试指南
│
├── src/                     # 核心源代码
│   ├── core/                # 核心业务模块
│   │   ├── face_recognizer.py     # 人脸识别 (MTCNN/InsightFace + ArcFace)
│   │   ├── behavior_analyzer.py   # 行为分析 (YOLOv8 + 姿态 + 骨架LSTM)
│   │   ├── skeleton_recognizer.py # 骨架动作识别 (AGCN/ST-GCN)
│   │   ├── video_processor.py     # 视频流处理 (RTSP/录像)
│   │   └── alert_manager.py       # 报警管理
│   ├── api/                 # API 层
│   │   ├── app.py           # Flask 应用创建
│   │   └── routes.py        # RESTful 路由
│   ├── db/                  # 数据层
│   │   └── models.py        # 数据库模型与 Repository
│   ├── utils/               # 工具
│   │   ├── logger.py
│   │   └── helpers.py
│   └── web/                 # 前端页面
│       ├── login.html
│       ├── dashboard.html
│       └── face_register.html
│
├── scripts/                 # 脚本
│   ├── download_models.py   # 模型下载
│   ├── download_skeleton_models.py
│   ├── init_face_db.py      # 人脸库初始化
│   ├── test_system.py       # 系统测试
│   └── ...
│
├── configs/                 # 模型配置 (如 ST-GCN)
├── data/                    # 数据目录
│   ├── face_db/             # 人脸特征库
│   ├── videos/
│   ├── snapshots/
│   └── datasets/
│
├── models/                  # 模型文件
│   └── weights/
│
├── logs/                    # 日志
└── tests/                   # (缺失 - 仅根目录有 test_*.py)
```

---

## 二、技术架构

| 模块 | 技术栈 |
|------|--------|
| 后端 | Flask + Flask-SocketIO + Flask-CORS |
| 人脸识别 | InsightFace / MTCNN + ArcFace 特征 |
| 目标检测 | YOLOv8 |
| 行为分析 | YOLOv8-Pose + LSTM / AGCN 骨架模型 |
| 数据库 | MySQL 8.0 + PyMySQL |
| 前端 | HTML5 + Vue.js + Element UI |
| 报警 | 声光 / 邮件 / 短信 / WebSocket |

---

## 三、已发现的 Bug 与不足

### 3.1 严重 Bug（会导致运行错误）

#### 1. `face_recognizer.py` - verify 方法

- **位置**: `verify()` 中 `_cosine_similarity` 与 `face_names` 使用
- **问题**: 
  - `self.face_db[person_id]` 为字典 `{feature, name, permission_level, ...}`，不是特征向量
  - `_cosine_similarity(feature, db_feature)` 应传入 `db_feature['feature']`
  - `self.face_names` 不存在，应使用 `db_feature['name']` 或 `db_feature.get('name', 'Unknown')`
- **修复建议**:
  ```python
  for person_id, person_info in self.face_db.items():
      db_feature = person_info.get('feature')
      if db_feature is None:
          continue
      similarity = self._cosine_similarity(feature, db_feature)
      similarities.append({
          'person_id': person_id,
          'name': person_info.get('name', 'Unknown'),
          ...
      })
  ```

#### 2. `face_recognizer.py` - save_face_database 重复定义

- **问题**: `save_face_database` 有两个版本：
  - 无参版本：保存 `self.face_db` 到 `face_db_path/face_db.pkl`
  - 有参版本：期望 `self.face_names` 并保存 `{features, names}`
- **影响**: `FaceDatabase` 调用有参版本时会因 `face_names` 不存在报错
- **建议**: 统一数据结构和接口，只保留一种格式

#### 3. `face_recognizer.py` - FaceDatabase 类

- **问题**: 使用 `self.recognizer.face_names`，但 `FaceRecognizer` 无此属性
- **建议**: 删除 `FaceDatabase` 或按新的 `face_db` 结构重写

#### 4. `video_processor.py` - VideoAnalyzer.analyze_stream

- **问题**: `behavior_results = self.behavior_analyzer.analyze_frame(frame)` 返回字典：
  ```python
  {'timestamp', 'detections', 'alerts'}
  ```
  代码中对 `behavior_results` 做 `for behavior in behavior_results`，实际在迭代键名
- **建议**:
  ```python
  for alert in behavior_results.get('alerts', []):
      if alert.get('type') in suspicious_behaviors:
          ...
  ```

#### 5. `routes.py` - analyze_image 接口

- **问题**: 
  - `behaviors = behavior_analyzer.analyze_frame(image)` 返回的是字典
  - `for behavior in behaviors` 会迭代 `timestamp/detections/alerts`
  - 传入 `model_path='models/lstm_behavior.pth'`，而 `BehaviorAnalyzer` 第一个参数应为 YOLOv8 路径
- **建议**:
  ```python
  behavior_analyzer = BehaviorAnalyzer(
      model_path='models/yolov8n.pt',  # 目标检测模型
      device='cpu'
  )
  # ...
  behavior_result = behavior_analyzer.analyze_frame(image)
  for alert in behavior_result.get('alerts', []):
      if alert.get('type') != 'normal':
          alerts.append(...)
  ```

#### 6. `scripts/test_system.py`

- **问题**: `from src.utils.alert import AlertManager`，项目中不存在 `src.utils.alert`
- **建议**: 改为 `from src.core.alert_manager import AlertManager`

---

### 3.2 设计与实现不足

| 类别 | 说明 |
|------|------|
| API 与 DB 脱节 | `routes.py` 中人员、区域、摄像头、报警等接口多为 `TODO`，未调用 `PersonRepository` 等 |
| 主程序与 API 未桥接 | `main.py` 创建了 `face_recognizer`、`behavior_analyzer` 等，但 `create_app` 未接收这些实例，API 每次自行 new |
| 配置密码明文 | `config.yaml` 中数据库密码明文，存在安全风险 |
| 依赖冲突 | `requirements.txt` 同时包含 `opencv-python` 与 `opencv-python-headless`；`face-recognition` 与 `insightface` 功能重叠 |
| 骨架模型路径 | `config.yaml` 中 `skeleton_model_path` 指向 `lstm_behavior.pth`，而 AGCN 应为 `agcn-joint.pth` |
| RTSP 流未对接 | `config.yaml` 中 `cameras.*.rtsp` 为空，`add_stream` 未与配置联动 |
| 缺少认证 | 登录页存在，但未见 JWT/Session 等认证机制 |
| 测试不完整 | 无 `tests/` 目录，根目录的 `test_*.py` 未与 pytest 统一 |
| 无 Docker | README 提到 Docker 部署，但项目中无 `Dockerfile` |
| Redis 未使用 | 配置中有 Redis，代码中未实际使用 |

---

## 四、运行与测试指南

### 4.1 环境准备

```bash
# 1. 进入项目目录
cd /Users/y/0154监控

# 2. 创建虚拟环境 (推荐)
python3 -m venv venv
source venv/bin/activate  # macOS/Linux

# 3. 安装依赖
pip install -r requirements.txt

# 4. 检查关键依赖
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "from ultralytics import YOLO; print('YOLOv8: OK')"
```

### 4.2 下载模型

```bash
# 使用 ultralytics 自动下载 YOLOv8
python scripts/download_models.py --yolov8

# 或手动下载 YOLOv8 目标检测 + 姿态
python scripts/download_models.py -d yolov8n
python scripts/download_models.py -d yolov8n-pose

# 骨架行为识别模型（可选）
python scripts/download_models.py -d agcn-joint
```

### 4.3 数据库配置

1. 创建 MySQL 数据库：
   ```sql
   CREATE DATABASE smart_monitor CHARACTER SET utf8mb4;
   ```

2. 修改 `config.yaml` 中 `database` 配置

3. 初始化表（启动时 `create_database` 会自动创建）

### 4.4 启动服务

```bash
# 启动主程序 (默认 http://0.0.0.0:8080)
python main.py

# 指定端口
python main.py --port 9000

# 指定配置文件
python main.py -c config.yaml
```

访问: http://localhost:8080 → 会跳转到登录页 `/login.html`

### 4.5 功能测试

#### 快速模型测试

```bash
# 测试 YOLOv8、人脸、视频处理
python test_models.py
```

#### 骨架行为识别集成测试

```bash
python test_integration.py
```

#### 人脸识别测试（需有含人脸的图片）

```bash
python scripts/test_system.py face -i data/snapshots/test_face.jpg
```

#### API 测试（服务已启动）

```bash
# 健康检查
curl http://localhost:8080/api/v1/health

# 人脸库列表
curl http://localhost:8080/api/v1/persons/face-db
```

### 4.6 测试前需修复的问题

在运行完整测试前，建议先修复前述关键 Bug，否则：

- 人脸识别 `verify` 会报错（`face_names` / `db_feature` 类型问题）
- `scripts/test_system.py` 会因 `AlertManager` 导入失败而报错
- `analyze_image` 接口会因 `BehaviorAnalyzer` 参数错误或迭代错误而异常

---

## 五、改进优先级建议

| 优先级 | 项目 |
|--------|------|
| P0 | 修复 `face_recognizer.verify` 中 `db_feature`、`face_names` 的使用 |
| P0 | 修复 `video_processor.VideoAnalyzer` 与 `routes.analyze_image` 对 `analyze_frame` 返回结构的处理 |
| P0 | 修复 `test_system.py` 的 `AlertManager` 导入路径 |
| P1 | 将 `main.py` 中的核心组件注入到 Flask app，供 API 复用 |
| P1 | 在 `routes.py` 中接入 Database/Repository，实现真实 CRUD |
| P2 | 完善认证与权限控制 |
| P2 | 补充 `tests/` 目录与 pytest 用例 |
| P2 | 添加 `Dockerfile` 与 docker-compose |
| P3 | 配置加密、日志轮转、监控等运维能力 |

---

## 六、总结

项目整体结构清晰，功能模块划分合理，人脸识别、行为分析、视频处理等核心流程齐全。当前主要问题集中在：

1. **人脸识别**：`verify` 与数据库结构不一致，存在属性缺失和类型误用
2. **行为分析**：多处将 `analyze_frame` 的字典返回值当列表使用
3. **集成度**：API 与主程序、数据库、配置之间的衔接不完整
4. **测试**：导入错误和用例不完整，影响验证效果

按上述优先级逐步修复后，可较稳定地进行联调和功能验证。

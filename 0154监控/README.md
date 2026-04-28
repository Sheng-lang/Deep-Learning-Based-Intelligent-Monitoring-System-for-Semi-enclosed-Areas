# 基于深度学习的半封闭区域智能监控系统

## 项目简介

SmartAreaMonitor 是一个基于深度学习的半封闭区域智能监控系统，集成了人脸识别、目标检测、行为分析等核心功能，实现对敏感区域的智能化监控和安全管理。

## 功能特性

- **人脸识别**: 基于 MTCNN + ArcFace 实现高精度人脸检测与特征比对
- **目标检测**: 采用 YOLOv8 实现实时目标检测
- **行为分析**: 融合 LSTM 模型识别攀爬、徘徊、遗留物品等可疑行为
- **权限管理**: 支持多级权限控制，区分管理员、员工、访客等
- **实时监控**: 多路视频流同时接入，支持 RTSP/WebSocket
- **智能报警**: 支持声光报警、短信通知、邮件提醒、WebSocket推送
- **边缘部署**: 支持模型轻量化优化，适配边缘设备部署

## 技术栈

- **后端**: Python 3.10+, Flask
- **深度学习**: PyTorch, YOLOv8, ArcFace, MTCNN
- **数据库**: MySQL 8.0
- **前端**: HTML5, Vue.js, Element UI
- **部署**: Docker, ONNX, TensorRT

## 项目结构

```
0154监控/
├── config/                 # 配置文件
│   └── config.yaml
├── data/                   # 数据目录
│   ├── datasets/           # 数据集
│   ├── faces/             # 人脸库
│   ├── videos/            # 视频存储
│   └── snapshots/         # 告警截图
├── models/                 # 模型文件
├── src/                    # 源代码
│   ├── core/              # 核心模块
│   │   ├── face_recognizer.py   # 人脸识别
│   │   ├── behavior_analyzer.py # 行为分析
│   │   ├── video_processor.py   # 视频处理
│   │   └── alert_manager.py     # 报警管理
│   ├── api/               # API服务
│   │   ├── app.py
│   │   └── routes.py
│   ├── db/                # 数据库
│   │   └── models.py
│   ├── utils/             # 工具
│   └── web/               # 前端页面
├── scripts/               # 脚本
│   ├── download_datasets.py
│   └── export_model.py
├── tests/                  # 测试
├── requirements.txt
├── main.py                # 主入口
└── README.md
```

## 快速开始

### 环境要求

- Python 3.10+
- CUDA 11.8+ (GPU支持)
- MySQL 8.0+

### 安装步骤

1. **克隆项目**
```bash
cd e:\DATA\project\0154监控
```

2. **创建虚拟环境**
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux
```

3. **安装依赖**
```bash
pip install -r requirements.txt
```

4. **配置数据库**

编辑 `config.yaml` 中的数据库配置：
```yaml
database:
  host: "localhost"
  port: 3306
  username: "root"
  password: "your_password"
  database: "smart_monitor"
```

5. **初始化数据库**
```bash
python -c "from src.db import create_database; from src.utils import load_config; db = create_database(load_config('config.yaml').get('database', {}))"
```

6. **下载模型**
```bash
# 下载 YOLOv8 模型
python scripts/download_datasets.py

# 或手动下载 yolov8n.pt 放到 models/ 目录
```

7. **启动服务**
```bash
python main.py
```

8. **访问系统**

打开浏览器访问: http://localhost:8080

默认账号: admin / admin

## 数据集收集

系统支持以下公开数据集:

- **300-W**: 人脸关键点检测
- **UTKFace**: 人脸属性识别
- **WFLW**: 面部标志点检测
- **FDDB**: 人脸检测基准

```bash
# 列出可用数据集
python scripts/download_datasets.py -l

# 下载数据集
python scripts/download_datasets.py -d UTKFace
```

## API 接口

### 人员管理
- `GET /api/v1/persons` - 获取人员列表
- `POST /api/v1/persons` - 创建人员
- `PUT /api/v1/persons/<id>` - 更新人员
- `DELETE /api/v1/persons/<id>` - 删除人员

### 区域管理
- `GET /api/v1/zones` - 获取区域列表
- `POST /api/v1/zones` - 创建区域
- `PUT /api/v1/zones/<id>` - 更新区域

### 摄像头管理
- `GET /api/v1/cameras` - 获取摄像头列表
- `POST /api/v1/cameras` - 添加摄像头
- `DELETE /api/v1/cameras/<id>` - 删除摄像头

### 报警管理
- `GET /api/v1/alerts` - 获取报警列表
- `PUT /api/v1/alerts/<id>/handle` - 处理报警
- `GET /api/v1/alerts/statistics` - 报警统计

## 性能指标

| 指标 | 目标值 |
|------|--------|
| 人脸识别准确率 | ≥95% |
| 权限鉴别准确率 | ≥98% |
| 行为识别准确率 | ≥85% |
| 实时监测延迟 | <1秒 |
| 并发监控路数 | ≥16路 |

## 模型优化与部署

### 导出为 ONNX
```bash
python scripts/export_model.py -m models/yolov8n.pt --format onnx
```

### 模型量化
```bash
python scripts/export_model.py -m models/yolov8n.pt --quantize dynamic
```

### 模型剪枝
```bash
python scripts/export_model.py -m models/yolov8n.pt --prune 0.3
```

### 边缘设备部署
```bash
python scripts/export_model.py -m models/yolov8n.onnx --device jetson_orin
```

## 报警配置

在 `config.yaml` 中配置报警方式:

```yaml
alert:
  sound_enabled: true      # 声音报警
  light_enabled: true     # 灯光报警
  sms_enabled: false      # 短信通知
  email_enabled: true     # 邮件通知
  push_enabled: true      # WebSocket推送
  alert_cooldown: 30      # 报警冷却时间(秒)
```

## 许可证

MIT License

## 联系方式

- 邮箱: support@smartmonitor.com
- 电话: 400-XXX-XXXX

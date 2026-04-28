# 智能监控系统测试方案

## 测试前准备

### 1. 环境检查

首先检查 Python 环境和依赖是否安装正确：

```powershell
cd e:\DATA\project\0154监控

# 检查 Python 版本
python --version

# 检查关键依赖
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import numpy; print('NumPy:', numpy.__version__)"
python -c "from ultralytics import YOLO; print('YOLOv8: OK')"
```

### 2. 下载模型文件

系统需要以下模型文件，放在 `models/` 目录：

- `yolov8n.pt` - 目标检测模型
- `mtcnn_face.pth` - 人脸检测模型  
- `arcface_weights.pth` - 人脸识别模型
- `lstm_behavior.pth` - 行为分析模型

下载 YOLOv8：
```bash
# 方法1: 使用脚本
python scripts/download_datasets.py

# 方法2: 直接下载
# 从 https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt 下载
```

### 3. 准备测试视频

在 `data/videos/` 目录放置测试视频：
- 包含人脸的视频 - 测试人脸识别
- 包含人员走动的视频 - 测试目标检测
- 包含可疑行为的视频 - 测试行为分析

---

## 功能测试

### 测试1: 目标检测 (YOLOv8)

创建测试脚本 `test_detection.py`：

```python
import cv2
import numpy as np
from ultralytics import YOLO
import yaml

# 加载配置
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# 加载模型
model = YOLO(config['detection']['model_path'])
model.to(config['detection']['device'])

# 测试图片
test_image = 'data/videos/test_person.jpg'

# 运行检测
results = model(test_image, conf=config['detection']['conf_threshold'])

# 打印结果
for r in results:
    print(f"检测到 {len(r.boxes)} 个目标")
    for box in r.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        print(f"  - 类别: {cls_id}, 置信度: {conf:.2f}")
```

运行测试：
```bash
python test_detection.py
```

**预期结果**：检测到图片中的 person、bag、box 等目标

---

### 测试2: 人脸识别

创建测试脚本 `test_face.py`：

```python
import cv2
import numpy as np
from src.core.face_recognizer import FaceRecognizer
import yaml

# 加载配置
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# 初始化人脸识别器
face_recognizer = FaceRecognizer(config)

# 测试图片
test_image = 'data/videos/test_face.jpg'

# 加载图片
img = cv2.imread(test_image)

# 检测人脸
faces = face_recognizer.detect_faces(img)

print(f"检测到 {len(faces)} 张人脸")

for i, face in enumerate(faces):
    print(f"  人脸 {i+1}: 位置 {face['box']}, 置信度 {face['confidence']:.2f}")
    
    # 比对特征
    if 'embedding' in face:
        # 与人脸库比对
        match = face_recognizer.match_face(face['embedding'])
        if match:
            print(f"    匹配结果: {match['name']} ({match['confidence']:.2f})")
        else:
            print(f"    匹配结果: 未授权人员")
```

运行测试：
```bash
python test_face.py
```

---

### 测试3: 行为分析

创建测试脚本 `test_behavior.py`：

```python
import cv2
import numpy as np
from src.core.behavior_analyzer import BehaviorAnalyzer
import yaml

# 加载配置
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# 初始化行为分析器
behavior_analyzer = BehaviorAnalyzer(config)

# 模拟连续帧（实际应从视频流读取）
test_frames = []  # 加载30帧视频序列

for frame in test_frames:
    result = behavior_analyzer.analyze(frame)
    
    if result['behavior'] != 'normal':
        print(f"检测到可疑行为: {result['behavior']}")
        print(f"  置信度: {result['confidence']:.2f}")
        print(f"  位置: {result['location']}")
```

---

### 测试4: 完整系统集成测试

创建测试脚本 `test_system.py`：

```python
import cv2
import time
from src.core.video_processor import VideoProcessor
from src.core.alert_manager import AlertManager
import yaml

# 加载配置
with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

# 初始化组件
video_processor = VideoProcessor(config)
alert_manager = AlertManager(config)

# 打开测试视频
video_path = 'data/videos/test_monitoring.mp4'
cap = cv2.VideoCapture(video_path)

frame_count = 0
alert_count = 0

print("开始视频流分析测试...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # 处理每一帧
    results = video_processor.process_frame(frame)
    
    # 检查报警
    if results.get('alerts'):
        for alert in results['alerts']:
            alert_count += 1
            print(f"报警 #{alert_count}: {alert['type']} - {alert['message']}")
    
    # 每100帧输出一次统计
    if frame_count % 100 == 0:
        print(f"已处理 {frame_count} 帧, 触发 {alert_count} 次报警")

cap.release()

print(f"\n测试完成!")
print(f"总帧数: {frame_count}")
print(f"总报警数: {alert_count}")
print(f"报警率: {alert_count/frame_count*100:.2f}%")
```

---

### 测试5: API 接口测试

启动服务后测试 API：

```powershell
# 启动服务
python main.py

# 测试各接口
curl http://localhost:8080/api/v1/cameras
curl http://localhost:8080/api/v1/persons
curl http://localhost:8080/api/v1/alerts
```

---

## 性能测试

### 测试脚本 `test_performance.py`：

```python
import time
import cv2
import numpy as np
from ultralytics import YOLO
import yaml

with open('config.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

model = YOLO(config['detection']['model_path'])

# 生成测试帧
test_frame = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)

# 测试延迟
latencies = []
for _ in range(100):
    start = time.time()
    model(test_frame, verbose=False)
    latencies.append(time.time() - start)

avg_latency = np.mean(latencies) * 1000
print(f"平均推理延迟: {avg_latency:.2f}ms")
print(f"是否满足<1秒要求: {avg_latency < 1000}")
```

---

## 测试检查清单

| 功能 | 测试项目 | 预期结果 | 实际结果 |
|------|----------|----------|----------|
| 目标检测 | 检测人 | 正确识别person类别 | |
| 目标检测 | 检测物品 | 正确识别bag/box类别 | |
| 人脸识别 | 人脸检测 | 正确检测出人脸位置 | |
| 人脸识别 | 人脸比对 | 匹配人脸库中的人员 | |
| 行为分析 | 徘徊检测 | 长时间徘徊触发报警 | |
| 行为分析 | 遗留物品 | 检测到遗留物品触发报警 | |
| 权限鉴别 | 授权人员 | 显示正常/员工标签 | |
| 权限鉴别 | 未授权人员 | 触发闯入报警 | |
| 实时性 | 推理延迟 | < 1秒/帧 | |
| 报警 | 声音报警 | 触发声光提示 | |
| 报警 | 记录保存 | 报警信息写入数据库 | |

---

## 运行所有测试

```bash
# 一键运行测试
python -m pytest tests/ -v

# 或单个运行
python test_detection.py
python test_face.py  
python test_behavior.py
python test_system.py
python test_performance.py
```

# -*- coding: utf-8 -*-
"""
人脸数据库管理工具
用于注册、删除、查询授权人员
"""

import os
import sys
import cv2
import argparse
import logging
from pathlib import Path

# 添加项目根目录
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_face_db(db_path="data/face_db"):
    """创建人脸数据库目录"""
    os.makedirs(db_path, exist_ok=True)
    logger.info(f"Created face database directory: {db_path}")
    return db_path


def list_faces(face_db_path="data/face_db"):
    """列出所有已注册的人脸"""
    import pickle
    
    db_file = os.path.join(face_db_path, "face_db.pkl")
    if not os.path.exists(db_file):
        logger.info("Face database is empty")
        return []
    
    with open(db_file, 'rb') as f:
        face_db = pickle.load(f)
    
    logger.info(f"Total registered faces: {len(face_db)}")
    print("\n" + "="*60)
    print(f"{'ID':<10} {'Name':<15} {'Level':<10} {'Registered':<20}")
    print("="*60)
    
    for person_id, info in face_db.items():
        name = info.get('name', 'Unknown')
        level = info.get('permission_level', 0)
        registered = info.get('registered_at', 0)
        import time
        reg_time = time.strftime('%Y-%m-%d %H:%M', time.localtime(registered))
        
        level_names = {0: "visitor", 1: "staff", 2: "manager", 3: "admin"}
        level_name = level_names.get(level, f"level_{level}")
        
        print(f"{person_id:<10} {name:<15} {level_name:<10} {reg_time:<20}")
    
    print("="*60)
    return face_db


def register_face(
    name: str,
    image_path: str,
    person_id: str = None,
    permission_level: int = 1,
    allowed_areas: list = None,
    face_db_path: str = "data/face_db"
):
    """注册新人脸"""
    import pickle
    from src.core.face_recognizer import FaceRecognizer
    
    # 创建数据库目录
    os.makedirs(face_db_path, exist_ok=True)
    
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"Failed to load image: {image_path}")
        return False
    
    # 生成ID
    if person_id is None:
        import time
        person_id = f"person_{int(time.time())}"
    
    # 初始化识别器
    logger.info("Initializing face recognizer...")
    recognizer = FaceRecognizer(
        detection_threshold=0.7,
        recognition_threshold=0.6,
        device="cpu",
        face_db_path=face_db_path
    )
    
    # 注册人脸
    success = recognizer.register_face(
        person_id=person_id,
        name=name,
        image=image,
        permission_level=permission_level,
        allowed_areas=allowed_areas
    )
    
    if success:
        logger.info(f"Successfully registered: {name} (ID: {person_id})")
    else:
        logger.error(f"Failed to register: {name}")
    
    return success


def delete_face(person_id: str, face_db_path: str = "data/face_db"):
    """删除已注册的人脸"""
    import pickle
    
    db_file = os.path.join(face_db_path, "face_db.pkl")
    if not os.path.exists(db_file):
        logger.error("Face database is empty")
        return False
    
    with open(db_file, 'rb') as f:
        face_db = pickle.load(f)
    
    if person_id not in face_db:
        logger.error(f"Person not found: {person_id}")
        return False
    
    name = face_db[person_id].get('name', 'Unknown')
    del face_db[person_id]
    
    with open(db_file, 'wb') as f:
        pickle.dump(face_db, f)
    
    logger.info(f"Deleted face: {name} (ID: {person_id})")
    return True


def capture_face(camera_id: int = 0, output_path: str = "data/face_db/capture.jpg"):
    """从摄像头捕获人脸"""
    import cv2
    
    cap = cv2.VideoCapture(camera_id)
    
    print("按 'SPACE' 拍照, 'ESC' 退出")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        cv2.imshow("Capture Face", frame)
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):
            cv2.imwrite(output_path, frame)
            print(f"Saved to: {output_path}")
            break
        elif key == 27:
            print("Cancelled")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    return output_path


def main():
    parser = argparse.ArgumentParser(description="人脸数据库管理工具")
    subparsers = parser.add_subparsers(dest='command', help='子命令')
    
    # 列出人脸
    subparsers.add_parser('list', help='列出所有已注册的人脸')
    
    # 注册人脸
    add_parser = subparsers.add_parser('add', help='注册新人脸')
    add_parser.add_argument('-n', '--name', required=True, help='人员姓名')
    add_parser.add_argument('-i', '--image', required=True, help='人脸图片路径')
    add_parser.add_argument('--id', help='人员ID (可选)')
    add_parser.add_argument('--level', type=int, default=1, help='权限级别 (0-3)')
    add_parser.add_argument('--areas', nargs='*', help='允许的区域列表')
    
    # 删除人脸
    del_parser = subparsers.add_parser('delete', help='删除已注册的人脸')
    del_parser.add_argument('--id', required=True, help='人员ID')
    
    # 捕获人脸
    capture_parser = subparsers.add_parser('capture', help='从摄像头捕获人脸')
    capture_parser.add_argument('-o', '--output', default='data/face_db/capture.jpg', help='输出路径')
    
    args = parser.parse_args()
    
    if args.command == 'list':
        list_faces()
    
    elif args.command == 'add':
        register_face(
            name=args.name,
            image_path=args.image,
            person_id=args.id,
            permission_level=args.level,
            allowed_areas=args.areas
        )
    
    elif args.command == 'delete':
        delete_face(args.id)
    
    elif args.command == 'capture':
        capture_face(output_path=args.output)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

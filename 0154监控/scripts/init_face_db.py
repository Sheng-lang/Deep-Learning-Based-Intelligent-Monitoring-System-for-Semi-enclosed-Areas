# -*- coding: utf-8 -*-
"""
初始化授权人脸库
添加示例授权人员
"""

import os
import sys
import numpy as np
import pickle
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 数据库路径
FACE_DB_PATH = "data/face_db"


def init_face_db():
    """初始化人脸数据库"""
    os.makedirs(FACE_DB_PATH, exist_ok=True)
    
    # 创建示例人脸数据（模拟已注册人员）
    # 注意：实际使用时需要用真实人脸图片注册
    face_db = {
        "admin_001": {
            'feature': np.random.randn(512).astype(np.float32),  # 实际会是真实特征
            'name': '管理员',
            'permission_level': 3,  # 管理员
            'allowed_areas': ['restricted_zone_1', 'restricted_zone_2'],
            'metadata': {'department': 'IT', 'position': '系统管理员'},
            'registered_at': 1700000000
        },
        "manager_001": {
            'feature': np.random.randn(512).astype(np.float32),
            'name': '张经理',
            'permission_level': 2,  # 经理
            'allowed_areas': ['restricted_zone_1'],
            'metadata': {'department': '研发', 'position': '研发经理'},
            'registered_at': 1700000001
        },
        "staff_001": {
            'feature': np.random.randn(512).astype(np.float32),
            'name': '李员工',
            'permission_level': 1,  # 员工
            'allowed_areas': [],
            'metadata': {'department': '研发', 'position': '工程师'},
            'registered_at': 1700000002
        },
        "visitor_001": {
            'feature': np.random.randn(512).astype(np.float32),
            'name': '访客A',
            'permission_level': 0,  # 访客
            'allowed_areas': [],
            'metadata': {'company': '访客公司', 'purpose': '参观'},
            'registered_at': 1700000003
        }
    }
    
    # 保存数据库
    db_file = os.path.join(FACE_DB_PATH, "face_db.pkl")
    with open(db_file, 'wb') as f:
        pickle.dump(face_db, f)
    
    print(f"[OK] 初始化人脸数据库: {db_file}")
    print(f"  已添加 {len(face_db)} 个示例人员")
    print("\n权限级别:")
    print("  0 - visitor (访客)")
    print("  1 - staff (员工)")
    print("  2 - manager (经理)")
    print("  3 - admin (管理员)")
    print("\n重要: 这些是示例数据，需要用真实人脸图片重新注册!")
    print("  python scripts/manage_faces.py add -n '姓名' -i '图片路径' --level 1")


if __name__ == "__main__":
    init_face_db()

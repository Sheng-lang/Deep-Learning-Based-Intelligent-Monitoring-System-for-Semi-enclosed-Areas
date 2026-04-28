# -*- coding: utf-8 -*-
"""
模型导出与优化脚本
支持模型剪枝、量化，适配边缘设备部署
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelOptimizer:
    """模型优化器"""
    
    def __init__(self, model_path: str, output_dir: str = "models/optimized"):
        self.model_path = model_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def export_to_onnx(
        self,
        input_shape: tuple = (1, 3, 640, 640),
        opset_version: int = 12,
        simplify: bool = True
    ) -> Optional[str]:
        """导出为ONNX格式"""
        try:
            import torch
            import onnx
            from onnxsim import simplify
            
            logger.info(f"Exporting to ONNX: {self.model_path}")
            
            # 加载模型
            model = self._load_model()
            model.eval()
            
            # 创建示例输入
            dummy_input = torch.randn(*input_shape)
            
            # 导出
            output_path = os.path.join(
                self.output_dir,
                os.path.basename(self.model_path).replace('.pt', '.onnx')
            )
            
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            
            # 简化ONNX
            if simplify:
                onnx_model = onnx.load(output_path)
                model_simp, check = simplify(onnx_model)
                onnx.save(model_simp, output_path)
                logger.info(f"ONNX model simplified")
            
            logger.info(f"ONNX model saved: {output_path}")
            return output_path
        
        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            return None
    
    def quantize_model(
        self,
        method: str = "dynamic",
        calibration_data: str = None
    ) -> Optional[str]:
        """量化模型"""
        try:
            import torch
            
            logger.info(f"Quantizing model using {method} method")
            
            # 加载模型
            model = self._load_model()
            model.eval()
            
            # 动态量化
            if method == "dynamic":
                quantized_model = torch.quantization.quantize_dynamic(
                    model,
                    {torch.nn.Linear, torch.nn.Conv2d},
                    dtype=torch.qint8
                )
            # 静态量化
            elif method == "static":
                model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
                torch.quantization.prepare(model, inplace=True)
                # 校准
                if calibration_data:
                    self._calibrate(model, calibration_data)
                torch.quantization.convert(model, inplace=True)
                quantized_model = model
            else:
                logger.error(f"Unknown quantization method: {method}")
                return None
            
            # 保存量化模型
            output_path = os.path.join(
                self.output_dir,
                os.path.basename(self.model_path).replace('.pt', f'_quant_{method}.pt')
            )
            torch.save(quantized_model.state_dict(), output_path)
            
            logger.info(f"Quantized model saved: {output_path}")
            return output_path
        
        except Exception as e:
            logger.error(f"Quantization failed: {e}")
            return None
    
    def prune_model(
        self,
        amount: float = 0.3,
        method: str = "l1"
    ) -> Optional[str]:
        """剪枝模型"""
        try:
            import torch
            from torch.nn.utils import prune
            
            logger.info(f"Pruning model: amount={amount}, method={method}")
            
            # 加载模型
            model = self._load_model()
            model.eval()
            
            # 应用剪枝
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Conv2d):
                    if method == "l1":
                        prune.l1_unstructured(module, name='weight', amount=amount)
                    elif method == "random":
                        prune.random_unstructured(module, name='weight', amount=amount)
            
            # 保存剪枝后的模型
            output_path = os.path.join(
                self.output_dir,
                os.path.basename(self.model_path).replace('.pt', f'_pruned_{int(amount*100)}.pt')
            )
            torch.save(model.state_dict(), output_path)
            
            logger.info(f"Pruned model saved: {output_path}")
            return output_path
        
        except Exception as e:
            logger.error(f"Pruning failed: {e}")
            return None
    
    def convert_to_tensorrt(
        self,
        input_shape: tuple = (1, 3, 640, 640),
        fp16: bool = True,
        int8: bool = False
    ) -> Optional[str]:
        """转换为TensorRT"""
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
            
            logger.info("Converting to TensorRT format")
            
            # 创建TensorRT builder
            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            config = builder.create_builder_config()
            
            # 设置精度
            if fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            if int8:
                config.set_flag(trt.BuilderFlag.INT8)
            
            # 构建引擎
            # 简化实现 - 实际需要完整的ONNX解析
            output_path = os.path.join(
                self.output_dir,
                os.path.basename(self.model_path).replace('.pt', '.engine')
            )
            
            logger.info(f"TensorRT engine would be saved to: {output_path}")
            return output_path
        
        except ImportError:
            logger.error("TensorRT not available")
            return None
        except Exception as e:
            logger.error(f"TensorRT conversion failed: {e}")
            return None
    
    def _load_model(self):
        """加载PyTorch模型"""
        import torch
        
        # 尝试加载YOLOv8
        try:
            from ultralytics import YOLO
            model = YOLO(self.model_path)
            return model.model
        except:
            pass
        
        # 通用加载
        return torch.load(self.model_path, map_location='cpu')
    
    def _calibrate(self, model, calibration_data: str):
        """校准模型用于静态量化"""
        logger.info("Calibrating model...")
        # 简化实现


class ModelExporter:
    """模型导出器 - 专门用于YOLOv8等模型"""
    
    def __init__(self, model_path: str = "models/yolov8n.pt"):
        self.model_path = model_path
    
    def export_yolov8(
        self,
        format: str = "onnx",
        simplify: bool = True,
        fp16: bool = True
    ) -> Optional[str]:
        """导出YOLOv8模型"""
        try:
            from ultralytics import YOLO
            
            logger.info(f"Exporting YOLOv8 to {format}")
            
            model = YOLO(self.model_path)
            
            # 导出
            export_path = model.export(
                format=format,
                simplify=simplify,
                fp16=fp16
            )
            
            logger.info(f"YOLOv8 exported: {export_path}")
            return export_path
        
        except Exception as e:
            logger.error(f"YOLOv8 export failed: {e}")
            return None
    
    def export_to_tflite(self) -> Optional[str]:
        """导出为TensorFlow Lite"""
        # 简化实现
        logger.info("TensorFlow Lite export not implemented")
        return None


class EdgeDeployer:
    """边缘设备部署器"""
    
    DEPLOY_CONFIGS = {
        'jetson_nano': {
            'input_shape': (1, 3, 640, 640),
            'precision': 'fp16',
            'max_batch_size': 1
        },
        'jetson_xavier': {
            'input_shape': (1, 3, 640, 640),
            'precision': 'fp16',
            'max_batch_size': 4
        },
        'jetson_orin': {
            'input_shape': (1, 3, 640, 640),
            'precision': 'fp16',
            'max_batch_size': 8
        },
        'edge_gateway': {
            'input_shape': (1, 3, 640, 640),
            'precision': 'int8',
            'max_batch_size': 2
        }
    }
    
    def __init__(self, device: str = "jetson_nano"):
        self.device = device
        self.config = self.DEPLOY_CONFIGS.get(device, self.DEPLOY_CONFIGS['edge_gateway'])
    
    def prepare_deployment_package(
        self,
        model_paths: Dict[str, str],
        output_dir: str = "deploy"
    ) -> bool:
        """准备部署包"""
        import shutil
        
        try:
            os.makedirs(output_dir, exist_ok=True)
            
            # 复制模型文件
            models_dir = os.path.join(output_dir, "models")
            os.makedirs(models_dir, exist_ok=True)
            
            for name, path in model_paths.items():
                if os.path.exists(path):
                    dest = os.path.join(models_dir, os.path.basename(path))
                    shutil.copy2(path, dest)
                    logger.info(f"Copied: {name} -> {dest}")
            
            # 复制配置文件
            if os.path.exists("config.yaml"):
                shutil.copy2("config.yaml", output_dir)
            
            # 复制推理代码
            inference_dir = os.path.join(output_dir, "inference")
            os.makedirs(inference_dir, exist_ok=True)
            
            logger.info(f"Deployment package prepared: {output_dir}")
            return True
        
        except Exception as e:
            logger.error(f"Deployment package preparation failed: {e}")
            return False
    
    def get_inference_code(self, framework: str = "onnx") -> str:
        """获取推理代码模板"""
        if framework == "onnx":
            return '''import onnxruntime as ort
import numpy as np
import cv2

class ONNXInference:
    def __init__(self, model_path):
        self.session = ort.InferenceSession(
            model_path,
            providers=['CPUExecutionProvider']
        )
        self.input_name = self.session.get_inputs()[0].name
    
    def preprocess(self, image):
        img = cv2.resize(image, (640, 640))
        img = img.transpose(2, 0, 1)
        img = np.expand_dims(img, axis=0).astype(np.float32) / 255.0
        return img
    
    def infer(self, image):
        input_data = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: input_data})
        return outputs[0]

# Usage
# inference = ONNXInference("model.onnx")
# result = inference.infer(image)
'''
        return ""


def main():
    parser = argparse.ArgumentParser(description='Model Optimization Tool')
    parser.add_argument('-m', '--model', required=True, help='Model path')
    parser.add_argument('-o', '--output', default='models/optimized', help='Output directory')
    parser.add_argument('--format', choices=['onnx', 'tensorrt', 'tflite'], default='onnx')
    parser.add_argument('--quantize', choices=['dynamic', 'static'], help='Quantization method')
    parser.add_argument('--prune', type=float, help='Pruning amount (0-1)')
    parser.add_argument('--device', choices=['jetson_nano', 'jetson_xavier', 'jetson_orin', 'edge_gateway'])
    args = parser.parse_args()
    
    optimizer = ModelOptimizer(args.model, args.output)
    
    if args.format == "onnx":
        optimizer.export_to_onnx()
    
    if args.quantize:
        optimizer.quantize_model(method=args.quantize)
    
    if args.prune:
        optimizer.prune_model(amount=args.prune)
    
    if args.device:
        deployer = EdgeDeployer(args.device)
        print(f"Device config: {deployer.config}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python
"""
Grounding Inference Script for StarVLA
用于测试训练好的VLM模型在grounding任务上的效果

Usage:
    python infer_grounding.py --checkpoint /path/to/checkpoint.pt --image /path/to/image.jpg --text "object description"
    python infer_grounding.py --checkpoint /path/to/checkpoint.pt --eval_jsonl /path/to/eval.jsonl --num_samples 10
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Optional

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from omegaconf import OmegaConf
from qwen_vl_utils import process_vision_info


def load_model(checkpoint_path: str, base_vlm: str = None):
    """
    加载训练好的模型
    
    Args:
        checkpoint_path: 模型checkpoint路径
        base_vlm: 基础VLM模型路径，如果为None则从config中读取
    """
    from starVLA.model.framework.base_framework import baseframework
    
    checkpoint_path = Path(checkpoint_path)
    
    # 加载模型
    model = baseframework.from_pretrained(checkpoint_path)
    model = model.cuda()
    model.eval()
    
    return model


def chat_grounding(model, image: Image.Image, text: str, max_new_tokens: int = 256) -> str:
    """
    使用模型进行 grounding 推理
    
    Args:
        model: 训练好的模型
        image: PIL Image
        text: grounding 查询文本
        max_new_tokens: 最大生成token数
        
    Returns:
        模型生成的文本（包含bbox坐标）
    """
    processor = model.qwen_vl_interface.processor
    vlm_model = model.qwen_vl_interface.model
    
    # 构建消息格式
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": text},
            ],
        }
    ]
    
    # 准备输入
    texts = [processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)]
    image_inputs, video_inputs = process_vision_info([messages])
    
    inputs = processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(vlm_model.device)
    
    # 生成
    vlm_model.eval()
    with torch.inference_mode():
        generated_ids = vlm_model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    
    # 解码输出
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    outputs = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    
    return outputs[0]


def parse_bbox_from_response(response: str) -> List[List[float]]:
    """
    从模型响应中解析 bbox 坐标
    
    Args:
        response: 模型响应文本
        
    Returns:
        解析出的bbox列表，每个bbox为[x1, y1, x2, y2]
    """
    bboxes = []
    try:
        # 尝试解析JSON格式
        data = json.loads(response)
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and "bbox_2d" in item:
                    bboxes.append(item["bbox_2d"])
                elif isinstance(item, list) and len(item) == 4:
                    bboxes.append(item)
        elif isinstance(data, dict) and "bbox_2d" in data:
            bboxes.append(data["bbox_2d"])
    except json.JSONDecodeError:
        # 尝试使用正则表达式提取
        import re
        pattern = r'\[[\d.,\s]+\]'
        matches = re.findall(pattern, response)
        for match in matches:
            try:
                coords = json.loads(match)
                if len(coords) == 4:
                    bboxes.append(coords)
            except:
                pass
    
    return bboxes


def normalize_bbox_to_image(bbox: List[float], image_size: tuple, input_range: int = 1000) -> List[float]:
    """
    将模型输出的归一化坐标转换为实际像素坐标
    
    Qwen VL 系列模型通常输出 0-1000 范围的归一化坐标
    
    Args:
        bbox: [x1, y1, x2, y2] 模型输出的坐标
        image_size: (width, height) 图片实际尺寸
        input_range: 模型输出坐标的范围（默认1000）
        
    Returns:
        转换后的像素坐标 [x1, y1, x2, y2]
    """
    width, height = image_size
    x1, y1, x2, y2 = bbox
    
    # 检查是否需要归一化转换
    # 如果坐标超过图片尺寸，说明是归一化坐标
    max_coord = max(x1, y1, x2, y2)
    if max_coord > max(width, height):
        # 转换归一化坐标到像素坐标
        x1 = x1 * width / input_range
        y1 = y1 * height / input_range
        x2 = x2 * width / input_range
        y2 = y2 * height / input_range
    
    # Clip 到图片范围内
    x1 = max(0, min(x1, width))
    y1 = max(0, min(y1, height))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    
    return [x1, y1, x2, y2]


def draw_bbox(image: Image.Image, bboxes: List[List[float]], labels: List[str] = None, 
              color="red", width=3, auto_normalize: bool = True) -> Image.Image:
    """
    在图像上绘制bbox
    
    Args:
        image: PIL Image
        bboxes: bbox列表
        labels: 标签列表
        color: 边框颜色
        width: 边框宽度
        auto_normalize: 是否自动转换归一化坐标
        
    Returns:
        绘制了bbox的图像
    """
    image = image.copy()
    draw = ImageDraw.Draw(image)
    image_size = image.size  # (width, height)
    
    # 尝试加载字体
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    for i, bbox in enumerate(bboxes):
        # 自动转换坐标
        if auto_normalize:
            bbox = normalize_bbox_to_image(bbox, image_size)
        
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        
        if labels and i < len(labels):
            draw.text((x1, y1 - 20), labels[i], fill=color, font=font)
    
    return image


def compute_iou(bbox1: List[float], bbox2: List[float]) -> float:
    """
    计算两个bbox的IoU
    
    Args:
        bbox1: [x1, y1, x2, y2]
        bbox2: [x1, y1, x2, y2]
        
    Returns:
        IoU值
    """
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    
    union_area = area1 + area2 - inter_area
    
    if union_area == 0:
        return 0.0
    
    return inter_area / union_area


def evaluate_single_sample(model, image_path: str, prompt: str, gt_bbox: List[float] = None,
                           save_vis: bool = True, output_dir: str = None) -> dict:
    """
    评估单个样本
    
    Args:
        model: 模型
        image_path: 图像路径
        prompt: grounding提示
        gt_bbox: ground truth bbox (可选)
        save_vis: 是否保存可视化结果
        output_dir: 输出目录
        
    Returns:
        评估结果字典
    """
    image = Image.open(image_path).convert("RGB")
    image_size = image.size  # (width, height)
    
    # 推理
    response = chat_grounding(model, image, prompt)
    pred_bboxes_raw = parse_bbox_from_response(response)
    
    # 转换预测的bbox坐标（模型可能输出归一化坐标）
    pred_bboxes = []
    for bbox in pred_bboxes_raw:
        normalized_bbox = normalize_bbox_to_image(bbox, image_size)
        pred_bboxes.append(normalized_bbox)
    
    result = {
        "image_path": image_path,
        "image_size": image_size,
        "prompt": prompt,
        "response": response,
        "pred_bboxes_raw": pred_bboxes_raw,  # 原始模型输出
        "pred_bboxes": pred_bboxes,  # 转换后的像素坐标
    }
    
    # 如果有ground truth，计算IoU
    if gt_bbox is not None:
        result["gt_bbox"] = gt_bbox
        if pred_bboxes:
            iou = compute_iou(pred_bboxes[0], gt_bbox)
            result["iou"] = iou
        else:
            result["iou"] = 0.0
    
    # 保存可视化
    if save_vis and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        vis_image = image.copy()
        
        # 绘制预测的bbox（红色）- 已经转换过坐标了
        if pred_bboxes:
            vis_image = draw_bbox(vis_image, pred_bboxes, color="red", width=3, auto_normalize=False)
        
        # 绘制GT bbox（绿色）
        if gt_bbox is not None:
            vis_image = draw_bbox(vis_image, [gt_bbox], color="green", width=3, auto_normalize=False)
        
        # 保存
        image_name = Path(image_path).stem
        vis_path = os.path.join(output_dir, f"{image_name}_vis.jpg")
        vis_image.save(vis_path)
        result["vis_path"] = vis_path
        
        # 打印调试信息
        print(f"  Image size: {image_size}")
        print(f"  Raw pred bboxes: {pred_bboxes_raw}")
        print(f"  Normalized pred bboxes: {pred_bboxes}")
    
    return result


def evaluate_jsonl(model, jsonl_path: str, num_samples: int = None, output_dir: str = None):
    """
    从JSONL文件评估多个样本
    
    Args:
        model: 模型
        jsonl_path: JSONL文件路径
        num_samples: 评估样本数量（None表示全部）
        output_dir: 输出目录
    """
    samples = []
    with open(jsonl_path, "r") as f:
        for line in f:
            samples.append(json.loads(line.strip()))
            if num_samples and len(samples) >= num_samples:
                break
    
    results = []
    ious = []
    
    for i, sample in enumerate(samples):
        image_path = sample["image"]
        conversations = sample["conversations"]
        
        # 提取prompt和gt
        prompt = None
        gt_response = None
        for conv in conversations:
            if conv["from"] == "human":
                prompt = conv["value"].replace("<image>\n", "").replace("<image>", "")
            elif conv["from"] == "gpt":
                gt_response = conv["value"]
        
        if prompt is None:
            continue
            
        # 解析GT bbox
        gt_bboxes = parse_bbox_from_response(gt_response) if gt_response else None
        if gt_bboxes:
            # GT bbox 也需要转换为像素坐标（因为数据集中存储的是归一化坐标）
            image = Image.open(image_path).convert("RGB")
            gt_bbox = normalize_bbox_to_image(gt_bboxes[0], image.size)
        else:
            gt_bbox = None
        
        print(f"\n[{i+1}/{len(samples)}] Processing: {image_path}")
        print(f"  Prompt: {prompt[:100]}...")
        
        result = evaluate_single_sample(
            model, 
            image_path, 
            prompt, 
            gt_bbox=gt_bbox,
            save_vis=True,
            output_dir=output_dir
        )
        
        print(f"  Response: {result['response'][:100]}...")
        print(f"  Pred bboxes: {result['pred_bboxes']}")
        if gt_bbox:
            print(f"  GT bbox: {gt_bbox}")
            print(f"  IoU: {result.get('iou', 'N/A'):.4f}")
            if "iou" in result:
                ious.append(result["iou"])
        
        results.append(result)
    
    # 汇总统计
    print("\n" + "="*60)
    print("Summary:")
    print(f"  Total samples: {len(results)}")
    if ious:
        print(f"  Mean IoU: {np.mean(ious):.4f}")
        print(f"  Median IoU: {np.median(ious):.4f}")
        print(f"  IoU@0.5 Accuracy: {sum(1 for x in ious if x >= 0.5) / len(ious):.4f}")
        print(f"  IoU@0.75 Accuracy: {sum(1 for x in ious if x >= 0.75) / len(ious):.4f}")
    
    # 保存结果
    if output_dir:
        result_path = os.path.join(output_dir, "eval_results.json")
        with open(result_path, "w") as f:
            json.dump({
                "results": results,
                "summary": {
                    "total_samples": len(results),
                    "mean_iou": np.mean(ious) if ious else None,
                    "median_iou": np.median(ious) if ious else None,
                    "iou_0.5_acc": sum(1 for x in ious if x >= 0.5) / len(ious) if ious else None,
                    "iou_0.75_acc": sum(1 for x in ious if x >= 0.75) / len(ious) if ious else None,
                }
            }, f, indent=2)
        print(f"\nResults saved to: {result_path}")
    
    return results


def interactive_demo(model, output_dir: str = None):
    """
    交互式demo
    """
    print("\n" + "="*60)
    print("Interactive Grounding Demo")
    print("Enter 'quit' to exit")
    print("="*60)
    
    while True:
        image_path = input("\nImage path: ").strip()
        if image_path.lower() == "quit":
            break
            
        if not os.path.exists(image_path):
            print(f"Error: File not found: {image_path}")
            continue
        
        prompt = input("Grounding prompt: ").strip()
        if prompt.lower() == "quit":
            break
        
        result = evaluate_single_sample(
            model,
            image_path,
            prompt,
            save_vis=True,
            output_dir=output_dir
        )
        
        print(f"\nResponse: {result['response']}")
        print(f"Predicted bboxes: {result['pred_bboxes']}")
        if "vis_path" in result:
            print(f"Visualization saved to: {result['vis_path']}")


def main():
    parser = argparse.ArgumentParser(description="Grounding Inference for StarVLA")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--image", type=str, default=None,
                        help="Single image path for inference")
    parser.add_argument("--text", type=str, default=None,
                        help="Grounding prompt text")
    parser.add_argument("--eval_jsonl", type=str, default=None,
                        help="JSONL file for batch evaluation")
    parser.add_argument("--num_samples", type=int, default=10,
                        help="Number of samples to evaluate")
    parser.add_argument("--output_dir", type=str, default="./grounding_results",
                        help="Output directory for results")
    parser.add_argument("--interactive", action="store_true",
                        help="Run interactive demo")
    
    args = parser.parse_args()
    
    print("Loading model...")
    model = load_model(args.checkpoint)
    print("Model loaded successfully!")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.interactive:
        interactive_demo(model, args.output_dir)
    elif args.image and args.text:
        # 单张图像推理
        result = evaluate_single_sample(
            model,
            args.image,
            args.text,
            save_vis=True,
            output_dir=args.output_dir
        )
        print(f"\nResponse: {result['response']}")
        print(f"Predicted bboxes: {result['pred_bboxes']}")
        if "vis_path" in result:
            print(f"Visualization saved to: {result['vis_path']}")
    elif args.eval_jsonl:
        # 批量评估
        evaluate_jsonl(
            model,
            args.eval_jsonl,
            num_samples=args.num_samples,
            output_dir=args.output_dir
        )
    else:
        print("Please specify either:")
        print("  1. --image and --text for single inference")
        print("  2. --eval_jsonl for batch evaluation")
        print("  3. --interactive for interactive demo")


if __name__ == "__main__":
    main()


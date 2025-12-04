#!/usr/bin/env python3
"""
YOLOv11 "Crop & Windowing" Predictor (Final Version)

1. 讀取原始 16-bit 圖片
2. Windowing (40, 400) -> 轉 8-bit
3. Center Crop (512 -> 448)
4. YOLO 推論 (Res 1408)
5. 座標還原 (加上裁切偏移量) -> 輸出 Submission

python predict.py --weights runs/yolov11x_p2_crop/yolo11x_p2_crop448_res1536_fold1/weights/best.pt --source ./testing_image --output ./submission.txt --resolution 1536 --conf 0.25 --min_votes 1
"""

import os
import argparse
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm
from PIL import Image
import warnings

warnings.filterwarnings('ignore')
os.environ['ULTRALYTICS_LOGGING_LEVEL'] = 'ERROR'

class CropEnsemblePredictor:
    def __init__(self, weights, conf_threshold=0.01, iou_threshold=0.5):
        self.conf = conf_threshold
        self.iou = iou_threshold
        self.device = '0' if torch.cuda.is_available() else 'cpu'
        self.models = []
        
        if isinstance(weights, str):
            weights = [weights]
            
        print(f"Initializing {len(weights)} models...")
        for w in weights:
            w_path = Path(w)
            if w_path.exists():
                try:
                    model = YOLO(str(w_path))
                    self.models.append(model)
                    print(f"  [OK] Loaded: {w_path}")
                except Exception as e:
                    print(f"  [Error] Failed to load {w_path}: {e}")
            else:
                print(f"  [Error] File not found: {w_path.absolute()}")
        
        if not self.models:
            raise FileNotFoundError("No valid models loaded.")

    def _is_in_roi(self, box, img_w, img_h):
        """ROI 過濾器 (針對 512x512 原圖)"""
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        norm_x = cx / img_w
        norm_y = cy / img_h
        
        # 根據您的熱力圖，保留中心區域，去除邊緣雜訊
        if 0.15 < norm_x < 0.85 and 0.15 < norm_y < 0.85:
            return True
        return False

    def predict_single_crop(self, model, img_arr, offset_x, offset_y, orig_w, orig_h, resolution):
        """
        針對裁切後的圖片進行預測，並還原座標
        """
        results = model.predict(
            source=img_arr,
            imgsz=resolution,
            conf=self.conf,
            iou=self.iou,
            augment=True,      # TTA 強制開啟
            verbose=False,
            device=self.device,
            half=True
        )
        
        boxes_list = []
        if results:
            result = results[0]
            # 這是裁切後圖片的尺寸 (應為 448x448)
            crop_h, crop_w = result.orig_shape 
            
            if result.boxes:
                xyxyn = result.boxes.xyxyn.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                
                for box_norm, score in zip(xyxyn, scores):
                    # 1. 算出在「裁切圖」上的絕對座標
                    cx1 = box_norm[0] * crop_w
                    cy1 = box_norm[1] * crop_h
                    cx2 = box_norm[2] * crop_w
                    cy2 = box_norm[3] * crop_h
                    
                    # 2. 加上偏移量 (Offset)，還原回「原圖 (512)」座標
                    rx1 = cx1 + offset_x
                    ry1 = cy1 + offset_y
                    rx2 = cx2 + offset_x
                    ry2 = cy2 + offset_y
                    
                    # 3. 轉整數並邊界保護
                    x1 = int(max(0, min(rx1, orig_w)))
                    y1 = int(max(0, min(ry1, orig_h)))
                    x2 = int(max(0, min(rx2, orig_w)))
                    y2 = int(max(0, min(ry2, orig_h)))

                    # 4. ROI 過濾 (二次確認)
                    if not self._is_in_roi([x1, y1, x2, y2], orig_w, orig_h):
                        continue

                    boxes_list.append({
                        'box': [x1, y1, x2, y2],
                        'score': float(score)
                    })
        return boxes_list

    def run(self, img_paths, resolution=1408, min_votes=1, crop_size=448):
        all_results = {} 
        
        # CT Windowing 參數 (必須與訓練一致)
        center, width = 40.0, 400.0
        min_val = center - width / 2
        max_val = center + width / 2
        
        for img_path in tqdm(img_paths, desc="Processing", ncols=80):
            img_name = img_path.stem 
            
            try:
                # --- 1. 讀取原始 16-bit 圖片 ---
                img = Image.open(img_path).convert('I') 
                arr = np.array(img).astype(np.float32)
                h, w = arr.shape # 應為 512x512
                
                # --- 2. 執行 Windowing ---
                arr = np.clip((arr - min_val) / (max_val - min_val) * 255.0, 0, 255).astype(np.uint8)
                
                # --- 3. 執行 Center Crop ---
                offset_y = (h - crop_size) // 2
                offset_x = (w - crop_size) // 2
                
                crop_img = arr[offset_y:offset_y+crop_size, offset_x:offset_x+crop_size]
                
                # 轉 RGB (YOLO 需求)
                crop_img_rgb = np.stack([crop_img]*3, axis=-1)

            except Exception as e:
                print(f"Error reading {img_path}: {e}")
                continue

            img_boxes = []
            # --- 4. 模型推論 ---
            for model in self.models:
                preds = self.predict_single_crop(
                    model, crop_img_rgb, 
                    offset_x, offset_y, 
                    w, h, 
                    resolution
                )
                img_boxes.extend(preds)
            
            # --- 5. WBF 融合 ---
            fused_boxes = self.wbf(img_boxes, min_votes=min_votes)
            all_results[img_name] = fused_boxes
            
        return all_results

    def wbf(self, boxes_list, min_votes=1):
        """Weighted Box Fusion (WBF)"""
        if not boxes_list:
            return []
            
        boxes_list = sorted(boxes_list, key=lambda x: x['score'], reverse=True)
        
        fused_boxes = []
        while boxes_list:
            best_box = boxes_list.pop(0)
            cluster = [best_box]
            
            remaining = []
            for other_box in boxes_list:
                iou = self.compute_iou(best_box['box'], other_box['box'])
                if iou > 0.55: 
                    cluster.append(other_box)
                else:
                    remaining.append(other_box)
            boxes_list = remaining
            
            if len(cluster) < min_votes:
                continue

            scores = np.array([b['score'] for b in cluster])
            coords = np.array([b['box'] for b in cluster])
            
            total_score = np.sum(scores)
            weighted_coords = np.sum(coords * scores[:, None], axis=0) / total_score
            
            avg_score = np.mean(scores)
            
            if len(self.models) > 1:
                boost = min(len(cluster) / len(self.models), 1.0) * 0.1
                final_score = min(avg_score * (1 + boost), 1.0)
            else:
                final_score = avg_score

            fused_boxes.append({
                'box': weighted_coords.astype(int).tolist(),
                'score': final_score
            })
            
        return fused_boxes

    @staticmethod
    def compute_iou(box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2]-box1[0]) * (box1[3]-box1[1])
        area2 = (box2[2]-box2[0]) * (box2[3]-box2[1])
        
        union = area1 + area2 - inter_area
        return inter_area / union if union > 0 else 0

def main():
    parser = argparse.ArgumentParser(description='YOLOv11 Crop & Windowing Predictor')
    parser.add_argument('--weights', nargs='+', required=True, help='Path(s) to best.pt files')
    parser.add_argument('--source', type=str, required=True, help='Path to testing images folder')
    parser.add_argument('--output', type=str, default='submission_crop.txt', help='Output txt path')
    
    # 預設解析度改為 1408 以配合您的訓練
    parser.add_argument('--resolution', type=int, default=1408, help='Inference resolution')
    
    parser.add_argument('--conf', type=float, default=0.15, help='Confidence threshold')
    parser.add_argument('--min_votes', type=int, default=1, help='Min votes')
    parser.add_argument('--crop_size', type=int, default=448, help='Crop size used in training')
    
    args = parser.parse_args()
    
    source_path = Path(args.source)
    if not source_path.exists():
        print(f"[Error] Source directory not found: {source_path.absolute()}")
        return
    
    img_paths = sorted(list(source_path.rglob('*.png')) + list(source_path.rglob('*.jpg')))
    print(f"Found {len(img_paths)} images in {args.source}")
    
    try:
        predictor = CropEnsemblePredictor(args.weights, conf_threshold=args.conf)
    except FileNotFoundError as e:
        print(f"[Error] {e}")
        return
    
    print(f"Starting prediction (Res: {args.resolution}, Crop: {args.crop_size}, Windowing: On)...")
    results = predictor.run(img_paths, resolution=args.resolution, min_votes=args.min_votes, crop_size=args.crop_size)
    
    print(f"Writing results to {args.output} ...")
    output_file = Path(args.output)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    total_boxes = 0
    with open(output_file, 'w', encoding='utf-8') as f:
        for img_name in sorted(results.keys()):
            boxes = results[img_name]
            for b in boxes:
                x1, y1, x2, y2 = map(int, b['box'])
                score = b['score']
                line = f"{img_name} 0 {score:.6f} {x1} {y1} {x2} {y2}\n"
                f.write(line)
                total_boxes += 1
                
    print(f"Prediction Complete.")
    print(f"Total detections: {total_boxes}")
    print(f"Output saved to: {output_file.absolute()}")

if __name__ == '__main__':
    main()
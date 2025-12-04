#!/usr/bin/env python3
"""
YOLOv11x-P2 "Center Crop" Training Script (Corrected Version)

python train.py --train_images ./training_image --train_labels ./training_label --resolution 1536 --batch_size 4 --epochs 30 --fold 1
"""
import os
import argparse
import random
import numpy as np
import torch
import yaml
from pathlib import Path
from ultralytics import YOLO
from shutil import rmtree
from PIL import Image
import gc
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')

# 針對 3090 顯存優化
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:512,expandable_segments:True'

# ==========================================
#  [修正] 中心裁切 + Windowing 前處理
# ==========================================
def preprocess_crop_dataset(src_img_dir, src_lbl_dir, dst_root, crop_size=448, orig_size=512):
    """
    1. 執行 CT Windowing (40, 400) 將影像轉為可見的 8-bit。
    2. 執行中心裁切 (512 -> 448)。
    3. 重新計算 Label 座標。
    """
    img_dest = Path(dst_root) / "images"
    lbl_dest = Path(dst_root) / "labels"
    
    # 清理舊資料
    if Path(dst_root).exists():
        print(f"清理舊的裁切資料夾: {dst_root}...")
        rmtree(dst_root)
    
    img_dest.mkdir(parents=True, exist_ok=True)
    lbl_dest.mkdir(parents=True, exist_ok=True)

    print(f"\n執行前處理: Windowing (40/400) + Center Crop ({orig_size}->{crop_size})")
    
    # CT Windowing 參數
    center, width = 40.0, 400.0
    min_val = center - width / 2
    max_val = center + width / 2

    # 計算裁切偏移量
    offset = (orig_size - crop_size) // 2
    
    src_images = sorted(list(Path(src_img_dir).rglob("*.png")))
    
    for img_path in tqdm(src_images, desc="Processing Images"):
        try:
            # 1. 讀取原始 16-bit 影像
            img = Image.open(img_path).convert('I') 
            arr = np.array(img).astype(np.float32)
            
            # 2. [關鍵修正] 執行 Windowing 轉換為 8-bit (0~255)
            # 這樣圖片才會有對比度，不會是全黑的
            arr = np.clip((arr - min_val) / (max_val - min_val) * 255.0, 0, 255).astype(np.uint8)
            
            # 3. 中心裁切
            # arr shape is (H, W)
            crop_img = arr[offset:offset+crop_size, offset:offset+crop_size]
            
            # 4. 存檔 (uint8 格式)
            save_path = img_dest / img_path.name
            Image.fromarray(crop_img).save(save_path)
            
            # 5. 處理 Label
            parent_name = img_path.parent.name
            lbl_name = img_path.stem + ".txt"
            src_lbl = Path(src_lbl_dir) / parent_name / lbl_name
            
            if src_lbl.exists() and src_lbl.stat().st_size > 0:
                with open(src_lbl, 'r') as f:
                    lines = f.readlines()
                
                new_lines = []
                for line in lines:
                    cls, x, y, w, h = map(float, line.strip().split())
                    
                    # 還原絕對座標
                    abs_x = x * orig_size
                    abs_y = y * orig_size
                    abs_w = w * orig_size
                    abs_h = h * orig_size
                    
                    # 減去偏移量
                    new_abs_x = abs_x - offset
                    new_abs_y = abs_y - offset
                    
                    # 檢查是否在裁切範圍內
                    if not (0 <= new_abs_x <= crop_size and 0 <= new_abs_y <= crop_size):
                        continue
                        
                    # 重新正規化
                    new_x = new_abs_x / crop_size
                    new_y = new_abs_y / crop_size
                    new_w = abs_w / crop_size
                    new_h = abs_h / crop_size
                    
                    # 邊界保護
                    new_x = max(0.0, min(1.0, new_x))
                    new_y = max(0.0, min(1.0, new_y))
                    new_w = max(0.0, min(1.0, new_w))
                    new_h = max(0.0, min(1.0, new_h))
                    
                    new_lines.append(f"{int(cls)} {new_x:.6f} {new_y:.6f} {new_w:.6f} {new_h:.6f}\n")
                
                if new_lines:
                    save_lbl_path = lbl_dest / lbl_name
                    with open(save_lbl_path, 'w') as f:
                        f.writelines(new_lines)
                        
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

    return str(dst_root)

# ==========================================
#  工具函數
# ==========================================
def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def create_yaml_config(train_path, val_path, output_path):
    config = {
        'path': os.path.abspath(os.path.dirname(train_path)), 
        'train': train_path,
        'val': val_path,
        'names': {0: 'aortic_valve'},
        'nc': 1
    }
    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)
    return output_path

def create_p2_yaml():
    p2_config = {
        'nc': 1,
        'scales': { 'x': [1.00, 1.00, 512] },
        'backbone': [
            [-1, 1, 'Conv', [64, 3, 2]],
            [-1, 1, 'Conv', [128, 3, 2]],
            [-1, 2, 'C3k2', [256, False, 0.25]],
            [-1, 1, 'Conv', [256, 3, 2]],
            [-1, 2, 'C3k2', [512, False, 0.25]],
            [-1, 1, 'Conv', [512, 3, 2]],
            [-1, 2, 'C3k2', [512, True]],
            [-1, 1, 'Conv', [1024, 3, 2]],
            [-1, 2, 'C3k2', [1024, True]],
            [-1, 1, 'SPPF', [1024, 5]], 
            [-1, 2, 'C2PSA', [1024]], 
        ],
        'head': [
            [-1, 1, 'nn.Upsample', [None, 2, 'nearest']],
            [[-1, 6], 1, 'Concat', [1]], 
            [-1, 2, 'C3k2', [512, False]], 

            [-1, 1, 'nn.Upsample', [None, 2, 'nearest']],
            [[-1, 4], 1, 'Concat', [1]], 
            [-1, 2, 'C3k2', [256, False]], 

            [-1, 1, 'nn.Upsample', [None, 2, 'nearest']],
            [[-1, 2], 1, 'Concat', [1]], 
            [-1, 2, 'C3k2', [128, False]], 

            [-1, 1, 'Conv', [128, 3, 2]],
            [[-1, 16], 1, 'Concat', [1]], 
            [-1, 2, 'C3k2', [256, False]], 

            [-1, 1, 'Conv', [256, 3, 2]],
            [[-1, 13], 1, 'Concat', [1]], 
            [-1, 2, 'C3k2', [512, False]], 

            [-1, 1, 'Conv', [512, 3, 2]],
            [[-1, 10], 1, 'Concat', [1]], 
            [-1, 2, 'C3k2', [1024, True]], 

            [[19, 22, 25, 28], 1, 'Detect', ['nc']]
        ]
    }
    yaml_path = "yolov11x-p2.yaml"
    with open(yaml_path, 'w') as f:
        yaml.dump(p2_config, f, sort_keys=False)
    return yaml_path

# ==========================================
#  主訓練流程
# ==========================================
def train_yolov11_p2(args):
    seed_everything(args.seed)
    print(f"\n{'='*60}\nYOLOv11x-P2 - Fold {args.fold}\n{'='*60}")
    
    device = '0' if torch.cuda.is_available() else 'cpu'
    torch.cuda.empty_cache(); gc.collect()

    # --- 1. 執行裁切前處理 ---
    cropped_root = f"./dataset_cropped_448"
    
    # 每次都重新檢查/生成，以防上次生成錯誤的黑圖
    preprocess_crop_dataset(args.train_images, args.train_labels, cropped_root, crop_size=448, orig_size=512)

    # --- 2. 準備 Train/Val Split ---
    all_images = sorted(list((Path(cropped_root) / "images").glob("*.png")))
    patients = sorted(list(set([p.name.split('_')[0] for p in all_images])))
    
    random.seed(args.seed)
    random.shuffle(patients)
    
    total = len(patients); fold_size = total // 5
    start = (args.fold - 1) * fold_size
    if args.fold == 5:
        val_p = patients[start:]
    else:
        val_p = patients[start:start+fold_size]
    train_p = [p for p in patients if p not in val_p]
    
    print(f"Train Patients: {len(train_p)}, Val Patients: {len(val_p)}")

    split_dir = Path(f"./splits_fold{args.fold}")
    split_dir.mkdir(exist_ok=True)
    
    train_txt = split_dir / "train.txt"
    val_txt = split_dir / "val.txt"
    
    with open(train_txt, 'w') as ft, open(val_txt, 'w') as fv:
        for img_path in all_images:
            p_name = img_path.name.split('_')[0]
            if p_name in train_p:
                ft.write(str(img_path.absolute()) + '\n')
            elif p_name in val_p:
                fv.write(str(img_path.absolute()) + '\n')

    data_yaml_path = create_yaml_config(str(train_txt.absolute()), str(val_txt.absolute()), f'./yolov11_p2_crop_fold{args.fold}.yaml')

    # --- 3. 訓練模型 ---
    model_cfg = create_p2_yaml()
    print("載入 YOLOv11x 預訓練權重...")
    model = YOLO(model_cfg).load('yolo11x.pt') 

    print(f"開始訓練... Epochs: {args.epochs}, ImgSz: {args.resolution}")
    
    try:
        model.train(
            data=data_yaml_path,
            epochs=args.epochs,
            batch=args.batch_size,
            imgsz=args.resolution,
            device=device,
            
            save=True,
            save_period=10,
            project=args.project,
            name=f'yolo11x_p2_crop448_res{args.resolution}_fold{args.fold}',
            exist_ok=True,
            
            pretrained=True,
            seed=args.seed,
            single_cls=True,
            verbose=True,
            plots=True,
            
            optimizer='SGD', 
            lr0=0.01,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            cos_lr=True,
            warmup_epochs=3.0,
            
            box=8.5,  
            cls=0.5,
            dfl=2.0,
            
            mosaic=0.0,      
            mixup=0.0,       
            copy_paste=0.0,  
            
            hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
            degrees=10.0,        
            translate=0.1, 
            scale=0.5,
            shear=0.0,
            perspective=0.0,
            flipud=0.5,
            fliplr=0.5,
            
            patience=50,
            close_mosaic=0, 
            amp=True,
            workers=8,
        )
        print("\n訓練完成")
    except RuntimeError as e:
        print(f"訓練錯誤: {e}")
        return None

    best_path = Path(f'{args.project}/yolo11x_p2_crop448_res{args.resolution}_fold{args.fold}/weights/best.pt')
    if best_path.exists():
        print(f"✓ 模型儲存: {best_path}")
    return str(best_path)

def main():
    parser = argparse.ArgumentParser(description='YOLOv11x-P2 Crop Training')
    parser.add_argument('--train_images', type=str, required=True, help='訓練圖片根目錄')
    parser.add_argument('--train_labels', type=str, required=True, help='訓練標註根目錄')
    
    parser.add_argument('--resolution', type=int, default=1280, help='訓練解析度')
    parser.add_argument('--batch_size', type=int, default=4, help='批次大小')
    parser.add_argument('--epochs', type=int, default=300, help='訓練輪次')
    parser.add_argument('--seed', type=int, default=42, help='隨機種子')
    parser.add_argument('--fold', type=int, default=1, choices=range(0, 6), help='Fold 編號')
    parser.add_argument('--project', type=str, default='./runs/yolov11x_p2_crop', help='儲存目錄')
    
    args = parser.parse_args()

    if args.resolution >= 1280 and args.batch_size > 4:
        print("警告: 1280px + Batch > 4 可能會在 24GB VRAM 上 OOM。建議 Batch=2 或 4。")

    best_model = train_yolov11_p2(args)
    if best_model:
        print(f"\n訓練流程結束! 最佳模型位於: {best_model}")

if __name__ == '__main__':
    main()
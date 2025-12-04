#!/usr/bin/env python3
"""
數據集檢查工具
檢查空標註、數據完整性、標註格式等問題

使用方法:
python check_dataset.py --train_images ./training_image --train_labels ./training_label
"""

import os
import argparse
from pathlib import Path
from collections import defaultdict
import json

def check_empty_labels(label_dir):
    """檢查空標註文件"""
    print("\n" + "=" * 80)
    print("檢查空標註文件...")
    print("=" * 80)
    
    label_path = Path(label_dir)
    empty_files = []
    invalid_files = []
    valid_files = []
    
    total_labels = 0
    
    for patient_dir in sorted(label_path.iterdir()):
        if not patient_dir.is_dir():
            continue
        
        for label_file in patient_dir.glob('*.txt'):
            total_labels += 1
            
            # 檢查文件大小
            file_size = label_file.stat().st_size
            
            if file_size == 0:
                empty_files.append(str(label_file.relative_to(label_path)))
                continue
            
            # 檢查內容
            try:
                with open(label_file, 'r') as f:
                    content = f.read().strip()
                    
                    if not content:
                        empty_files.append(str(label_file.relative_to(label_path)))
                    else:
                        # 驗證格式
                        lines = content.split('\n')
                        valid = True
                        for line in lines:
                            parts = line.strip().split()
                            if len(parts) != 5:  # class x y w h
                                invalid_files.append({
                                    'file': str(label_file.relative_to(label_path)),
                                    'line': line,
                                    'reason': f'格式錯誤: 應該5個值，實際{len(parts)}個'
                                })
                                valid = False
                                break
                            
                            # 檢查數值範圍
                            try:
                                cls, x, y, w, h = map(float, parts)
                                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                                    invalid_files.append({
                                        'file': str(label_file.relative_to(label_path)),
                                        'line': line,
                                        'reason': f'座標超出範圍 [0,1]'
                                    })
                                    valid = False
                                    break
                            except ValueError:
                                invalid_files.append({
                                    'file': str(label_file.relative_to(label_path)),
                                    'line': line,
                                    'reason': '無法解析為數字'
                                })
                                valid = False
                                break
                        
                        if valid:
                            valid_files.append(str(label_file.relative_to(label_path)))
            
            except Exception as e:
                invalid_files.append({
                    'file': str(label_file.relative_to(label_path)),
                    'reason': f'讀取錯誤: {str(e)}'
                })
    
    # 顯示結果
    print(f"\n總標註文件數: {total_labels}")
    print(f"✓ 有效標註: {len(valid_files)} ({len(valid_files)/total_labels*100:.1f}%)")
    print(f"⚠ 空標註: {len(empty_files)} ({len(empty_files)/total_labels*100:.1f}%)")
    print(f"✗ 格式錯誤: {len(invalid_files)} ({len(invalid_files)/total_labels*100:.1f}%)")
    
    if empty_files:
        print(f"\n空標註文件列表（前10個）:")
        for f in empty_files[:10]:
            print(f"  - {f}")
        if len(empty_files) > 10:
            print(f"  ... 還有 {len(empty_files)-10} 個")
    
    if invalid_files:
        print(f"\n格式錯誤文件列表（前10個）:")
        for item in invalid_files[:10]:
            if isinstance(item, dict):
                print(f"  - {item['file']}")
                print(f"    原因: {item['reason']}")
                if 'line' in item:
                    print(f"    內容: {item['line']}")
        if len(invalid_files) > 10:
            print(f"  ... 還有 {len(invalid_files)-10} 個")
    
    return {
        'total': total_labels,
        'valid': len(valid_files),
        'empty': len(empty_files),
        'invalid': len(invalid_files),
        'empty_files': empty_files,
        'invalid_files': invalid_files
    }

def check_image_label_correspondence(image_dir, label_dir):
    """檢查圖片和標註的對應關係"""
    print("\n" + "=" * 80)
    print("檢查圖片與標註對應關係...")
    print("=" * 80)
    
    image_path = Path(image_dir)
    label_path = Path(label_dir)
    
    images_without_labels = []
    labels_without_images = []
    matched_pairs = []
    
    # 統計每個患者
    patient_stats = defaultdict(lambda: {
        'images': 0,
        'labels': 0,
        'matched': 0
    })
    
    for patient_dir in sorted(image_path.iterdir()):
        if not patient_dir.is_dir():
            continue
        
        patient_name = patient_dir.name
        patient_label_dir = label_path / patient_name
        
        # 獲取所有圖片
        images = {img.stem for img in patient_dir.glob('*.png')}
        patient_stats[patient_name]['images'] = len(images)
        
        # 獲取所有標註
        labels = set()
        if patient_label_dir.exists():
            labels = {lbl.stem for lbl in patient_label_dir.glob('*.txt')}
            patient_stats[patient_name]['labels'] = len(labels)
        
        # 找出不匹配的
        unmatched_images = images - labels
        unmatched_labels = labels - images
        matched = images & labels
        
        patient_stats[patient_name]['matched'] = len(matched)
        
        for img in unmatched_images:
            images_without_labels.append(f"{patient_name}/{img}.png")
        
        for lbl in unmatched_labels:
            labels_without_images.append(f"{patient_name}/{lbl}.txt")
        
        matched_pairs.extend([f"{patient_name}/{m}" for m in matched])
    
    # 顯示統計
    total_images = sum(s['images'] for s in patient_stats.values())
    total_labels = sum(s['labels'] for s in patient_stats.values())
    total_matched = sum(s['matched'] for s in patient_stats.values())
    
    print(f"\n總圖片數: {total_images}")
    print(f"總標註數: {total_labels}")
    print(f"✓ 匹配對數: {total_matched} ({total_matched/total_images*100:.1f}%)")
    print(f"⚠ 圖片無標註: {len(images_without_labels)} ({len(images_without_labels)/total_images*100:.1f}%)")
    print(f"⚠ 標註無圖片: {len(labels_without_images)}")
    
    # 按患者顯示詳細信息
    print(f"\n每位患者的統計:")
    print(f"{'患者':<15} {'圖片數':<10} {'標註數':<10} {'匹配數':<10} {'匹配率':<10}")
    print("-" * 60)
    
    for patient, stats in sorted(patient_stats.items()):
        match_rate = stats['matched'] / stats['images'] * 100 if stats['images'] > 0 else 0
        print(f"{patient:<15} {stats['images']:<10} {stats['labels']:<10} {stats['matched']:<10} {match_rate:<10.1f}%")
    
    if images_without_labels:
        print(f"\n圖片無標註範例（前10個）:")
        for img in images_without_labels[:10]:
            print(f"  - {img}")
        if len(images_without_labels) > 10:
            print(f"  ... 還有 {len(images_without_labels)-10} 個")
    
    if labels_without_images:
        print(f"\n標註無圖片範例（前10個）:")
        for lbl in labels_without_images[:10]:
            print(f"  - {lbl}")
        if len(labels_without_images) > 10:
            print(f"  ... 還有 {len(labels_without_images)-10} 個")
    
    return {
        'total_images': total_images,
        'total_labels': total_labels,
        'matched': total_matched,
        'images_without_labels': len(images_without_labels),
        'labels_without_images': len(labels_without_images),
        'patient_stats': dict(patient_stats)
    }

def check_label_statistics(label_dir):
    """統計標註信息"""
    print("\n" + "=" * 80)
    print("標註內容統計...")
    print("=" * 80)
    
    label_path = Path(label_dir)
    
    bbox_counts = []  # 每個文件的邊界框數量
    bbox_sizes = []   # 邊界框大小
    bbox_centers = [] # 邊界框中心
    
    for patient_dir in sorted(label_path.iterdir()):
        if not patient_dir.is_dir():
            continue
        
        for label_file in patient_dir.glob('*.txt'):
            try:
                with open(label_file, 'r') as f:
                    lines = [l.strip() for l in f.readlines() if l.strip()]
                    
                    if not lines:
                        continue
                    
                    bbox_counts.append(len(lines))
                    
                    for line in lines:
                        parts = line.split()
                        if len(parts) == 5:
                            cls, x, y, w, h = map(float, parts)
                            bbox_sizes.append((w, h))
                            bbox_centers.append((x, y))
            except:
                continue
    
    if bbox_counts:
        import numpy as np
        
        print(f"\n每張圖片的邊界框數量:")
        print(f"  最小: {min(bbox_counts)}")
        print(f"  最大: {max(bbox_counts)}")
        print(f"  平均: {np.mean(bbox_counts):.2f}")
        print(f"  中位數: {np.median(bbox_counts):.2f}")
        
        if bbox_sizes:
            widths = [w for w, h in bbox_sizes]
            heights = [h for w, h in bbox_sizes]
            
            print(f"\n邊界框尺寸（正規化座標）:")
            print(f"  寬度 - 最小: {min(widths):.4f}, 最大: {max(widths):.4f}, 平均: {np.mean(widths):.4f}")
            print(f"  高度 - 最小: {min(heights):.4f}, 最大: {max(heights):.4f}, 平均: {np.mean(heights):.4f}")
            
            # 轉換為像素（假設512x512）
            print(f"\n邊界框尺寸（512x512 像素）:")
            print(f"  寬度 - 最小: {min(widths)*512:.0f}px, 最大: {max(widths)*512:.0f}px, 平均: {np.mean(widths)*512:.0f}px")
            print(f"  高度 - 最小: {min(heights)*512:.0f}px, 最大: {max(heights)*512:.0f}px, 平均: {np.mean(heights)*512:.0f}px")
    
    return {
        'bbox_counts': bbox_counts,
        'bbox_sizes': bbox_sizes,
        'bbox_centers': bbox_centers
    }

def generate_report(results, output_file='dataset_report.json'):
    """生成檢查報告"""
    print("\n" + "=" * 80)
    print("生成報告...")
    print("=" * 80)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"✓ 報告已保存: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='數據集檢查工具')
    
    parser.add_argument('--train_images', type=str, required=True,
                       help='訓練圖片目錄')
    parser.add_argument('--train_labels', type=str, required=True,
                       help='訓練標註目錄')
    parser.add_argument('--output', type=str, default='dataset_report.json',
                       help='報告輸出路徑')
    
    args = parser.parse_args()
    
    # 檢查路徑
    if not Path(args.train_images).exists():
        print(f"圖片目錄不存在: {args.train_images}")
        return
    
    if not Path(args.train_labels).exists():
        print(f"標註目錄不存在: {args.train_labels}")
        return
    
    print("=" * 80)
    print("開始檢查數據集")
    print("=" * 80)
    print(f"圖片目錄: {args.train_images}")
    print(f"標註目錄: {args.train_labels}")
    
    # 執行檢查
    results = {}
    
    # 1. 檢查空標註
    results['empty_labels'] = check_empty_labels(args.train_labels)
    
    # 2. 檢查對應關係
    results['correspondence'] = check_image_label_correspondence(
        args.train_images, args.train_labels
    )
    
    # 3. 統計標註信息
    results['statistics'] = check_label_statistics(args.train_labels)
    
    # 生成報告
    generate_report(results, args.output)
    
    # 總結
    print("\n" + "=" * 80)
    print("檢查完成！總結:")
    print("=" * 80)
    
    empty_count = results['empty_labels']['empty']
    invalid_count = results['empty_labels']['invalid']
    unmatched_images = results['correspondence']['images_without_labels']
    
    if empty_count == 0 and invalid_count == 0 and unmatched_images == 0:
        print("數據集完全正常，沒有發現問題！")
    else:
        print("發現以下問題:")
        if empty_count > 0:
            print(f"  - {empty_count} 個空標註文件")
        if invalid_count > 0:
            print(f"  - {invalid_count} 個格式錯誤的標註")
        if unmatched_images > 0:
            print(f"  - {unmatched_images} 張圖片沒有標註（這是正常的，因為不是所有圖片都有主動脈瓣）")
    
    print(f"\n詳細報告: {args.output}")

if __name__ == '__main__':
    main()
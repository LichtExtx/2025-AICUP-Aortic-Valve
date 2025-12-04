#!/usr/bin/env python3
"""
數據集分布分析工具
診斷訓練集、驗證集、測試集的差異

使用方式:
python dataset_distribution_analyzer.py --train_images ./training_image --val_images ./datasets_yolov11_fixed_1536/val/images --test_images ./testing_image --output_dir ./analysis_results
"""

import os
import argparse
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import json

class DatasetAnalyzer:
    """數據集分析器"""
    
    def __init__(self):
        self.results = {}
        
    def analyze_dataset(self, dataset_path, name):
        """分析單個數據集"""
        print(f"\n{'='*80}")
        print(f"分析 {name}")
        print('='*80)
        
        # 收集所有圖片
        images = []
        dataset_path = Path(dataset_path)
        
        if (dataset_path / 'images').exists():
            # YOLO 格式
            img_dir = dataset_path / 'images'
        else:
            # 直接是圖片目錄
            img_dir = dataset_path
        
        # 遍歷所有患者目錄或直接圖片
        if any(p.is_dir() for p in img_dir.iterdir()):
            # 有患者子目錄
            for patient_dir in img_dir.iterdir():
                if patient_dir.is_dir():
                    images.extend(list(patient_dir.glob('*.png')))
        else:
            # 直接是圖片
            images.extend(list(img_dir.glob('*.png')))
        
        print(f"找到 {len(images)} 張圖片")
        
        # 統計指標
        stats = {
            'count': len(images),
            'intensities': [],
            'contrasts': [],
            'sizes': [],
            'aspect_ratios': [],
            'mean_values': [],
            'std_values': [],
            'edge_densities': [],
            'histogram_spreads': [],
        }
        
        # 採樣分析（全部分析太慢）
        sample_size = min(len(images), 1000)
        sampled_images = np.random.choice(images, sample_size, replace=False)
        
        print(f"採樣 {sample_size} 張進行詳細分析...")
        
        for img_path in tqdm(sampled_images, desc=f"分析 {name}"):
            try:
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                
                if img is None:
                    continue
                
                # 1. 圖片尺寸
                h, w = img.shape
                stats['sizes'].append((h, w))
                stats['aspect_ratios'].append(w / h)
                
                # 2. 強度統計
                mean_val = img.mean()
                std_val = img.std()
                stats['mean_values'].append(mean_val)
                stats['std_values'].append(std_val)
                stats['intensities'].append(mean_val)
                
                # 3. 對比度 (標準差/平均值)
                contrast = std_val / (mean_val + 1e-6)
                stats['contrasts'].append(contrast)
                
                # 4. 邊緣密度
                edges = cv2.Canny(img, 50, 150)
                edge_density = edges.sum() / (h * w * 255)
                stats['edge_densities'].append(edge_density)
                
                # 5. 直方圖分布
                hist, _ = np.histogram(img, bins=256, range=(0, 256))
                hist_spread = np.percentile(img, 95) - np.percentile(img, 5)
                stats['histogram_spreads'].append(hist_spread)
                
            except Exception as e:
                print(f"處理圖片失敗: {img_path}, 錯誤: {e}")
                continue
        
        # 計算統計量
        summary = {
            'count': stats['count'],
            'mean_intensity': {
                'mean': np.mean(stats['intensities']),
                'std': np.std(stats['intensities']),
                'min': np.min(stats['intensities']),
                'max': np.max(stats['intensities']),
            },
            'contrast': {
                'mean': np.mean(stats['contrasts']),
                'std': np.std(stats['contrasts']),
            },
            'size': {
                'most_common': max(set(stats['sizes']), key=stats['sizes'].count),
                'unique_sizes': len(set(stats['sizes'])),
            },
            'aspect_ratio': {
                'mean': np.mean(stats['aspect_ratios']),
                'std': np.std(stats['aspect_ratios']),
            },
            'edge_density': {
                'mean': np.mean(stats['edge_densities']),
                'std': np.std(stats['edge_densities']),
            },
            'histogram_spread': {
                'mean': np.mean(stats['histogram_spreads']),
                'std': np.std(stats['histogram_spreads']),
            },
        }
        
        self.results[name] = {
            'summary': summary,
            'raw_stats': stats,
        }
        
        # 打印摘要
        print(f"\n{name} 統計摘要:")
        print(f"  圖片數量: {summary['count']}")
        print(f"  平均強度: {summary['mean_intensity']['mean']:.2f} ± {summary['mean_intensity']['std']:.2f}")
        print(f"  強度範圍: [{summary['mean_intensity']['min']:.1f}, {summary['mean_intensity']['max']:.1f}]")
        print(f"  平均對比度: {summary['contrast']['mean']:.4f} ± {summary['contrast']['std']:.4f}")
        print(f"  最常見尺寸: {summary['size']['most_common']}")
        print(f"  唯一尺寸數: {summary['size']['unique_sizes']}")
        print(f"  長寬比: {summary['aspect_ratio']['mean']:.4f} ± {summary['aspect_ratio']['std']:.4f}")
        print(f"  邊緣密度: {summary['edge_density']['mean']:.6f} ± {summary['edge_density']['std']:.6f}")
        print(f"  直方圖跨度: {summary['histogram_spread']['mean']:.2f} ± {summary['histogram_spread']['std']:.2f}")
        
        return summary
    
    def compare_datasets(self, output_dir):
        """對比數據集差異"""
        print(f"\n{'='*80}")
        print("數據集對比分析")
        print('='*80)
        
        if len(self.results) < 2:
            print("需要至少 2 個數據集進行對比")
            return
        
        # 創建輸出目錄
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 1. 對比平均強度
        self._plot_comparison('mean_intensity', 'mean', '平均強度分布', output_dir)
        
        # 2. 對比對比度
        self._plot_comparison('contrast', 'mean', '對比度分布', output_dir)
        
        # 3. 對比邊緣密度
        self._plot_comparison('edge_density', 'mean', '邊緣密度分布', output_dir)
        
        # 4. 對比直方圖跨度
        self._plot_comparison('histogram_spread', 'mean', '直方圖跨度分布', output_dir)
        
        # 5. 生成差異報告
        self._generate_difference_report(output_dir)
        
        print(f"\n✓ 分析結果已保存到: {output_dir}")
    
    def _plot_comparison(self, metric, stat_type, title, output_dir):
        """繪製對比圖"""
        plt.figure(figsize=(12, 6))
        
        names = list(self.results.keys())
        values = [self.results[name]['summary'][metric][stat_type] for name in names]
        stds = [self.results[name]['summary'][metric].get('std', 0) for name in names]
        
        x = np.arange(len(names))
        plt.bar(x, values, yerr=stds, capsize=5, alpha=0.7)
        plt.xticks(x, names)
        plt.ylabel('Value')
        plt.title(title)
        plt.grid(axis='y', alpha=0.3)
        
        # 標注數值
        for i, (v, s) in enumerate(zip(values, stds)):
            plt.text(i, v, f'{v:.2f}\n±{s:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(output_dir / f'{metric}_comparison.png', dpi=150)
        plt.close()
    
    def _generate_difference_report(self, output_dir):
        """生成差異報告"""
        report = []
        report.append("="*80)
        report.append("數據集差異分析報告")
        report.append("="*80)
        report.append("")
        
        names = list(self.results.keys())
        
        if len(names) >= 2:
            # 假設第一個是參考（訓練/驗證），其他是對比（測試）
            ref_name = names[0]
            ref_data = self.results[ref_name]['summary']
            
            for comp_name in names[1:]:
                comp_data = self.results[comp_name]['summary']
                
                report.append(f"\n{ref_name} vs {comp_name}:")
                report.append("-"*80)
                
                # 平均強度差異
                ref_intensity = ref_data['mean_intensity']['mean']
                comp_intensity = comp_data['mean_intensity']['mean']
                intensity_diff = abs(ref_intensity - comp_intensity)
                intensity_pct = (intensity_diff / ref_intensity) * 100
                
                report.append(f"1. 平均強度差異:")
                report.append(f"   {ref_name}: {ref_intensity:.2f}")
                report.append(f"   {comp_name}: {comp_intensity:.2f}")
                report.append(f"   差異: {intensity_diff:.2f} ({intensity_pct:.2f}%)")
                if intensity_pct > 5:
                    report.append(f" 警告: 強度差異 > 5%，可能是 CT Window 不同！")
                
                # 對比度差異
                ref_contrast = ref_data['contrast']['mean']
                comp_contrast = comp_data['contrast']['mean']
                contrast_diff = abs(ref_contrast - comp_contrast)
                contrast_pct = (contrast_diff / ref_contrast) * 100
                
                report.append(f"\n2. 對比度差異:")
                report.append(f"   {ref_name}: {ref_contrast:.4f}")
                report.append(f"   {comp_name}: {comp_contrast:.4f}")
                report.append(f"   差異: {contrast_diff:.4f} ({contrast_pct:.2f}%)")
                if contrast_pct > 10:
                    report.append(f" 警告: 對比度差異 > 10%，可能影響檢測！")
                
                # 邊緣密度差異
                ref_edge = ref_data['edge_density']['mean']
                comp_edge = comp_data['edge_density']['mean']
                edge_diff = abs(ref_edge - comp_edge)
                edge_pct = (edge_diff / ref_edge) * 100
                
                report.append(f"\n3. 邊緣密度差異:")
                report.append(f"   {ref_name}: {ref_edge:.6f}")
                report.append(f"   {comp_name}: {comp_edge:.6f}")
                report.append(f"   差異: {edge_diff:.6f} ({edge_pct:.2f}%)")
                if edge_pct > 15:
                    report.append(f" 警告: 邊緣密度差異 > 15%，圖像質量可能不同！")
                
                # 直方圖跨度差異
                ref_hist = ref_data['histogram_spread']['mean']
                comp_hist = comp_data['histogram_spread']['mean']
                hist_diff = abs(ref_hist - comp_hist)
                hist_pct = (hist_diff / ref_hist) * 100
                
                report.append(f"\n4. 直方圖跨度差異:")
                report.append(f"   {ref_name}: {ref_hist:.2f}")
                report.append(f"   {comp_name}: {comp_hist:.2f}")
                report.append(f"   差異: {hist_diff:.2f} ({hist_pct:.2f}%)")
                if hist_pct > 10:
                    report.append(f" 警告: 直方圖跨度差異 > 10%，動態範圍不同！")
                
                report.append("")
        
        # 總結建議
        report.append("\n" + "="*80)
        report.append("總結與建議")
        report.append("="*80)
        report.append("")
        
        # 檢查是否有顯著差異
        has_issues = False
        
        if len(names) >= 2:
            ref_name = names[0]
            for comp_name in names[1:]:
                ref_data = self.results[ref_name]['summary']
                comp_data = self.results[comp_name]['summary']
                
                ref_intensity = ref_data['mean_intensity']['mean']
                comp_intensity = comp_data['mean_intensity']['mean']
                intensity_pct = abs(ref_intensity - comp_intensity) / ref_intensity * 100
                
                ref_contrast = ref_data['contrast']['mean']
                comp_contrast = comp_data['contrast']['mean']
                contrast_pct = abs(ref_contrast - comp_contrast) / ref_contrast * 100
                
                if intensity_pct > 5:
                    has_issues = True
                    report.append(f" {comp_name} 的平均強度與 {ref_name} 差異 {intensity_pct:.1f}%")
                    report.append("   建議: 檢查 CT Window 設定，考慮重新預處理數據")
                    report.append("")
                
                if contrast_pct > 10:
                    has_issues = True
                    report.append(f" {comp_name} 的對比度與 {ref_name} 差異 {contrast_pct:.1f}%")
                    report.append("   建議: 可能來自不同設備或掃描協議，考慮數據標準化")
                    report.append("")
        
        if not has_issues:
            report.append("✓ 數據集分布較為一致，domain shift 較小")
            report.append("  驗證-測試 gap 可能來自其他因素（模型容量、過擬合等）")
        
        # 保存報告
        report_text = '\n'.join(report)
        print(report_text)
        
        with open(output_dir / 'difference_report.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        # 保存 JSON 格式的原始數據
        with open(output_dir / 'analysis_data.json', 'w', encoding='utf-8') as f:
            # 轉換 numpy 類型為 Python 原生類型
            json_results = {}
            for name, data in self.results.items():
                json_results[name] = {
                    'summary': self._convert_to_json_serializable(data['summary'])
                }
            json.dump(json_results, f, indent=2)
    
    def _convert_to_json_serializable(self, obj):
        """轉換 numpy 類型為 JSON 可序列化類型"""
        if isinstance(obj, dict):
            return {k: self._convert_to_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_to_json_serializable(item) for item in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

def main():
    parser = argparse.ArgumentParser(description='數據集分布分析工具')
    
    parser.add_argument('--train_images', type=str,
                       help='訓練集圖片目錄')
    parser.add_argument('--val_images', type=str,
                       help='驗證集圖片目錄')
    parser.add_argument('--test_images', type=str, required=True,
                       help='測試集圖片目錄')
    parser.add_argument('--output_dir', type=str, default='./analysis_results',
                       help='輸出目錄')
    
    args = parser.parse_args()
    
    analyzer = DatasetAnalyzer()
    
    # 分析各個數據集
    if args.train_images and Path(args.train_images).exists():
        analyzer.analyze_dataset(args.train_images, '訓練集')
    
    if args.val_images and Path(args.val_images).exists():
        analyzer.analyze_dataset(args.val_images, '驗證集')
    
    if Path(args.test_images).exists():
        analyzer.analyze_dataset(args.test_images, '測試集')
    
    # 對比分析
    analyzer.compare_datasets(args.output_dir)
    
    print(f"\n{'='*80}")
    print("分析完成！")
    print(f"{'='*80}")
    print(f"結果保存在: {args.output_dir}")
    print(f"  - difference_report.txt: 文字報告")
    print(f"  - analysis_data.json: 原始數據")
    print(f"  - *.png: 對比圖表")

if __name__ == '__main__':
    main()
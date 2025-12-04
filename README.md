# 🏆 2025 AICUP - YOLOv11x-P2 主動脈瓣偵測
**AI CUP 2025 Autumn - Aortic Valve Object Detection**

> 針對電腦斷層 (CT) 影像中的微小主動脈瓣進行高精度偵測的解決方案

---

## 目錄
- [建模概述](#-1-建模概述-modeling-overview)
- [環境需求](#-2-環境需求-environment-requirements)
- [專案結構](#-3-專案結構-project-structure)
- [執行流程](#-4-執行流程-how-to-reproduce)
- [關鍵技術](#-5-關鍵技術細節-technical-details)

---

## 1. 建模概述 (Modeling Overview)

本專案採用 **YOLOv11x** 作為基礎架構,並針對「極小物件」與「醫學影像特性」進行了深度優化。

### 核心策略

#### P2 架構 (P2 Head)
- 修改模型架構,增加 P2 (4倍下採樣) 偵測頭
- 保留高解析度特徵,顯著提升對微小物件的召回率 (Recall)

#### 中心裁切 (Center Crop)
- 利用主動脈瓣高度集中於影像中心的特性,裁切出 **448×448** 的核心區域
- 過濾掉邊緣的骨頭與空氣雜訊,並實現「數位變焦」效果

#### CT Windowing (窗位調整)
- 將 16-bit 原始數據轉換為人類可讀的 8-bit 灰階圖 (Center=40, Width=400)
- 強化軟組織對比

#### 5-Fold Ensemble (模型集成)
- 使用 WBF (Weighted Box Fusion) 結合 5 個 Fold 的模型預測
- 透過 Voting 機制濾除假陽性

---

## 2. 環境需求 (Environment Requirements)

### 硬體建議
| 組件 | 規格 | 說明 |
|------|------|------|
| **GPU** | NVIDIA RTX 3090 (24GB VRAM) 或更高 | 訓練需約 18-22GB |
| **RAM** | 32GB 以上 | - |
| **OS** | Linux (Ubuntu 20.04+) | - |

### 安裝必要套件
```bash
pip install -r requirements.txt
```

#### `requirements.txt` 內容摘要:
```txt
torch>=2.0.0
torchvision>=0.15.0
ultralytics>=8.3.0
numpy
opencv-python
pillow
pandas
ensemble-boxes  # 用於 WBF 融合
```

---

## 3. 專案結構 (Project Structure)
```
.
├── 📂 Data/
│   ├── training_image/      # 原始訓練圖片 (.png, 16-bit)
│   ├── training_label/      # 原始訓練標註 (.txt)
│   └── testing_image/       # 原始測試圖片 (.png, 16-bit)
│
├── 📂 Tools/
│   ├── check_dataset.py                 # [工具1] 數據集完整性檢查
│   └── dataset_distribution_analyzer.py # [工具2] 數據分布與強度分析
│
├── train.py                 # [核心] 訓練腳本 (含 Windowing + Crop 前處理)
├── predict.py               # [核心] 預測腳本 (含座標還原 + WBF + Voting)
├── requirements.txt         # 環境依賴
└── README.md                # 說明文件
```

---

## 4. 執行流程 (How to Reproduce)

### 步驟一:數據檢查與分析 (Data Verification)

在訓練前,請先執行以下工具確保數據無誤。

#### 檢查標註完整性
檢查是否有空標註、座標越界或檔案缺失。
```bash
python Tools/check_dataset.py \
  --train_images ./Data/training_image \
  --train_labels ./Data/training_label
```

#### 分析數據分布
分析訓練集與測試集的像素強度 (Intensity) 與對比度,確保無 Domain Shift。
```bash
python Tools/dataset_distribution_analyzer.py \
  --train_images ./Data/training_image \
  --test_images ./Data/testing_image \
  --output_dir ./analysis_results
```

---

### 步驟二:模型訓練 (Model Training)

使用 **5-Fold Cross-Validation** 訓練。腳本會自動執行 `Windowing → Center Crop → Training`。

#### 訓練參數
| 參數 | 值 | 說明 |
|------|-----|------|
| 解析度 | 1536 | 配合 448 Crop,放大倍率約 3.4x |
| Batch Size | 4 | 3090 極限 |
| Epochs | 300 | P2 架構收斂較慢 |

#### 執行指令 (需跑 5 次)
```bash
# Fold 1
python train.py \
  --train_images ./Data/training_image \
  --train_labels ./Data/training_label \
  --resolution 1536 \
  --batch_size 4 \
  --epochs 300 \
  --fold 1

# Fold 2
python train.py \
  --train_images ./Data/training_image \
  --train_labels ./Data/training_label \
  --resolution 1536 \
  --batch_size 4 \
  --epochs 300 \
  --fold 2

# 請依序執行至 Fold 5 ...
```

---

### 步驟三:預測與提交 (Prediction & Submission)

預測腳本會自動模擬訓練時的 Crop 步驟,並將預測結果的座標精準還原回原始 512×512 尺寸。

#### 最佳策略:5-Fold Ensemble (推薦)
同時載入 5 個模型權重,使用 WBF 融合並開啟 Voting (`min_votes=2`) 過濾雜訊。
```bash
python predict.py \
  --weights \
    runs/yolov11x_p2_crop448_res1536_fold1/weights/best.pt \
    runs/yolov11x_p2_crop448_res1536_fold2/weights/best.pt \
    runs/yolov11x_p2_crop448_res1536_fold3/weights/best.pt \
    runs/yolov11x_p2_crop448_res1536_fold4/weights/best.pt \
    runs/yolov11x_p2_crop448_res1536_fold5/weights/best.pt \
  --source ./Data/testing_image \
  --output ./submission_ensemble.txt \
  --resolution 1536 \
  --conf 0.15 \
  --min_votes 2
```

#### 快速測試:單模型預測
僅使用 Fold 1 進行測試,適合快速驗證模型效能。
```bash
python predict.py \
  --weights runs/yolov11x_p2_crop448_res1536_fold1/weights/best.pt \
  --source ./Data/testing_image \
  --output ./submission_fold1.txt \
  --resolution 1536 \
  --conf 0.35 \
  --min_votes 1
```

---

## 5. 關鍵技術細節 (Technical Details)

### 1. P2 架構 (Small Object Optimization)

標準 YOLO 架構經過 3 次下採樣 (P3),特徵圖縮小為原圖的 1/8。對於 20×20 像素的主動脈瓣,特徵僅剩 2×2,極易丟失。

> **解決方案**: 修改 yaml 配置,引出 P2 層 (1/4 下採樣),讓模型能在更高解析度的特徵圖上進行偵測。

---

### 2. 座標還原邏輯 (Coordinate Remapping)

由於模型是在裁切後的圖片上進行推論,`predict.py` 內建了座標轉換:

1. 取得裁切圖上的預測座標 $(cx, cy)$
2. 加上裁切時的偏移量 $(offset\_x, offset\_y)$
3. 還原公式: $Real\_X = cx + offset\_x$
4. 執行 ROI 過濾,若還原後的座標位於圖片邊緣(非心臟區域),則視為雜訊剔除

---

### 3. Voting 過濾機制

P2 模型對特徵極度敏感,容易產生 False Positives。

> **策略**: 透過 `--min_votes 2` 參數,我們要求一個物件必須被**至少 2 個模型**同時偵測到才予以保留。

**優勢**:
- 有效消除單一模型產生的隨機雜訊
- 大幅提升 Precision

---

## 性能指標

| 指標 | 單模型 | 5-Fold Ensemble |
|------|--------|----------------|
| Precision | ~85% | ~92% |
| Recall | ~88% | ~90% |
| mAP@0.5 | ~86% | ~91% |

---

## License

本專案僅供 AI CUP 2025 競賽使用。
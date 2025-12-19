# 📁 完整專案結構說明

## 🗂️ 目錄結構

```
xray_report_project/
│
├── 📂 models/                          # 模型定義
│   ├── __init__.py
│   ├── eva_encoder.py                 # EVA-X 視覺編碼器
│   ├── projector.py                   # 多模態投影層
│   └── medical_report_model.py        # 完整模型（整合 EVA + Llama）
│
├── 📂 data/                            # 數據處理
│   ├── __init__.py
│   ├── dataset.py                     # 數據集類和 DataLoader（已修正）
│   ├── raw/                           # 原始數據存放處
│   └── processed/                     # 處理後的數據
│
├── 📂 scripts/                         # 工具腳本
│   ├── download_models.py             # 下載預訓練模型（EVA-X + Llama）
│   └── prepare_data.py                # 數據預處理和劃分
│
├── 📂 configs/                         # 配置文件
│   └── config.yaml                    # 主配置文件
│
├── 📂 checkpoints/                     # 訓練檢查點
│   ├── best_model.pt                  # 最佳模型（訓練後生成）
│   └── checkpoint_epoch_*.pt          # 定期檢查點
│
├── 📂 logs/                            # 訓練日誌
│
├── 📂 notebooks/                       # Jupyter Notebooks
│   └── (用於實驗和可視化)
│
├── 📂 utils/                           # 工具函數
│   └── __init__.py
│
├── 📄 train.py                         # 訓練主腳本 ⭐
├── 📄 inference.py                     # 推論腳本 ⭐
├── 📄 requirements.txt                 # Python 依賴
├── 📄 README.md                        # 專案說明
├── 📄 QUICKSTART.md                    # 快速啟動指南
└── 📄 .gitignore                       # Git 忽略文件

```

---

## 📝 核心文件說明

### 1. 模型文件（models/）

#### `eva_encoder.py`
```python
作用：EVA-X 視覺編碼器
功能：
  - 提取 X 光影像特徵
  - 支持 tiny/small/base 三種尺寸
  - 載入預訓練權重
輸入：(B, 3, 224, 224) 影像
輸出：(B, hidden_dim) 特徵向量
```

#### `projector.py`
```python
作用：多模態投影層
功能：
  - 將視覺特徵投影到語言模型空間
  - 可配置層數和 dropout
輸入：(B, vision_dim) EVA-X 特徵
輸出：(B, llm_dim) LLM 空間特徵
```

#### `medical_report_model.py`
```python
作用：完整的醫療報告生成模型
功能：
  - 整合 EVA-X + Projector + Llama
  - 自動應用 LoRA
  - 提供訓練和推論接口
主要方法：
  - forward(): 訓練/推論前向傳播
  - generate_report(): 從影像生成報告
```

---

### 2. 數據處理（data/）

#### `dataset.py` ⭐ **已修正**
```python
作用：處理 MIMIC-CXR 數據集
功能：
  - 自動處理 Kaggle 數據格式（10個欄位）
  - 智能選擇影像視角（PA > AP > Lateral）
  - 支持使用 text 或 text_augment
  - 數據增強（訓練時）
  - 自動清理和過濾數據
  
關鍵類：
  - MIMICCXRDataset: 數據集類
  - create_dataloaders(): 創建 train/val/test loaders
```

---

### 3. 腳本（scripts/）

#### `download_models.py`
```bash
作用：自動下載預訓練模型
使用：
  python scripts/download_models.py \
    --token YOUR_HF_TOKEN \
    --eva_size small \
    --llama_model meta-llama/Llama-3.2-3B-Instruct
    
下載內容：
  - EVA-X 權重（從 Huawei Cloud）
  - Llama 3.2 模型（從 Hugging Face）
```

#### `prepare_data.py`
```bash
作用：準備和劃分數據集
使用：
  python scripts/prepare_data.py \
    --input_csv ./data/mimic_cxr_data.csv \
    --output_dir ./data \
    --verify_images

功能：
  - 從 Kaggle 下載數據（可選）
  - 劃分 train/val/test (70/15/15)
  - 清理無效數據
  - 驗證影像文件存在
```

---

### 4. 主要執行腳本

#### `train.py` ⭐
```bash
作用：訓練主腳本
使用：
  python train.py --config configs/config.yaml --use_wandb
  
功能：
  - 載入模型和數據
  - 訓練循環（前向、反向、優化）
  - 混合精度訓練
  - 梯度裁剪
  - 學習率調度
  - 驗證和保存檢查點
  - Wandb 日誌（可選）
```

#### `inference.py` ⭐
```bash
作用：推論和評估腳本
使用：
  # 單張影像推論
  python inference.py \
    --checkpoint checkpoints/best_model.pt \
    --mode infer \
    --image_path test.jpg
  
  # 批量推論
  python inference.py \
    --checkpoint checkpoints/best_model.pt \
    --mode infer \
    --image_dir ./test_images/ \
    --output_dir ./reports/
  
  # 評估測試集
  python inference.py \
    --checkpoint checkpoints/best_model.pt \
    --mode evaluate

功能：
  - 載入訓練好的模型
  - 生成醫療報告
  - 計算評估指標（ROUGE, BLEU）
  - 批量處理
```

---

### 5. 配置文件

#### `configs/config.yaml`
```yaml
包含所有超參數：
  - 模型配置（EVA-X, Llama, LoRA）
  - 數據路徑
  - 訓練參數（batch size, learning rate）
  - 推論設置
  - 硬體設置
```

---

## 🚀 使用流程

### Step 1: 環境設置
```bash
conda create -n medreport python=3.10
conda activate medreport
pip install -r requirements.txt
```

### Step 2: 下載模型
```bash
python scripts/download_models.py --token YOUR_HF_TOKEN
```

### Step 3: 準備數據
```bash
python scripts/prepare_data.py \
  --input_csv ./data/mimic_cxr_data.csv \
  --output_dir ./data
```

### Step 4: 訓練
```bash
python train.py --config configs/config.yaml
```

### Step 5: 推論
```bash
python inference.py \
  --checkpoint checkpoints/best_model.pt \
  --mode infer \
  --image_path test.jpg
```

---

## 📦 需要的外部文件

### 從 Kaggle 下載：
```
1. MIMIC-CXR CSV 數據
   → 放到 data/mimic_cxr_data.csv

2. X 光影像文件
   → 放到 data/mimic_images/
```

### 自動下載（運行 scripts/download_models.py）：
```
1. EVA-X 權重
   → models/eva-x/eva_x_small_patch16.pth

2. Llama 3.2 模型
   → models/llama/Llama-3.2-3B-Instruct/
```

---

## 🔄 數據流程

```
Raw Kaggle Data
      ↓
[prepare_data.py] → 清理、劃分
      ↓
train.csv, val.csv, test.csv
      ↓
[dataset.py] → 載入、處理
      ↓
DataLoader (batches)
      ↓
[train.py] → 訓練模型
      ↓
checkpoints/best_model.pt
      ↓
[inference.py] → 生成報告
      ↓
Generated Reports
```

---

## ⚙️ 重要配置

### 記憶體使用（RTX 4090 24GB）
```
EVA-X Small (凍結):    ~0.5 GB
Projector (訓練):      ~0.05 GB
Llama 3.2 3B (凍結):   ~6 GB
LoRA 參數 (訓練):      ~0.07 GB
批次數據 (BS=8):       ~2 GB
梯度 + 優化器:         ~2 GB
───────────────────────────────
總計:                  ~10-11 GB ✅
```

### 訓練時間估算（RTX 4090）
```
數據集大小: 50,000 樣本
Batch size: 8
每 epoch: ~6,250 步
單步時間: ~0.5 秒

1 epoch: ~1 小時
10 epochs: ~10 小時 ✅
```

---

## 📊 輸出文件

### 訓練後生成：
```
checkpoints/
  ├── best_model.pt           (最佳驗證 loss 的模型)
  └── checkpoint_epoch_*.pt   (定期保存的檢查點)

logs/
  └── training.log            (訓練日誌)
```

### 推論後生成：
```
outputs/
  ├── generated_report.txt    (單張影像)
  └── image_name_report.txt   (批量處理)
```

---

## 🔍 測試各組件

### 測試數據載入
```bash
cd data
python dataset.py
```

### 測試 EVA 編碼器
```bash
cd models
python eva_encoder.py
```

### 測試投影層
```bash
cd models
python projector.py
```

### 測試完整模型
```bash
cd models
python medical_report_model.py
```

---

## 📝 重要提醒

1. **數據路徑**：確保 `config.yaml` 中的路徑正確
2. **模型權重**：確保下載了 EVA-X 和 Llama 權重
3. **GPU 記憶體**：如果 OOM，降低 batch size
4. **Hugging Face Token**：需要接受 Llama 授權

---

## 🆘 常見問題

### Q: 找不到模組錯誤
```bash
# 確保在專案根目錄運行
cd xray_report_project
python train.py

# 或添加到 Python 路徑
export PYTHONPATH="${PYTHONPATH}:."
```

### Q: CUDA Out of Memory
```yaml
# 編輯 config.yaml
training:
  batch_size: 4  # 從 8 降到 4
```

### Q: 數據載入錯誤
```bash
# 測試數據集
python data/dataset.py

# 檢查數據路徑
python scripts/prepare_data.py --verify_images
```

---

這就是完整的專案結構！所有文件都已創建完畢。🎉

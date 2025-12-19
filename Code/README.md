# 🏥 Chest X-Ray Medical Report Generation

基於 EVA-X 和 Llama 3.2 的胸部 X 光醫療報告自動生成系統

## 📋 專案簡介

本專案實現了一個端到端的醫療影像報告生成系統，使用：
- **EVA-X**: 專門為醫學 X 光設計的視覺編碼器
- **Llama 3.2**: Meta 最新的輕量級語言模型 (1B/3B)
- **LoRA**: 參數高效微調，降低訓練成本

### 系統架構

```
X-Ray Image → EVA-X Encoder → Multimodal Projector → Llama 3.2 LLM → Medical Report
```

## 🚀 快速開始

### 1. 環境設置

```bash
# 建立虛擬環境
conda create -n medreport python=3.10
conda activate medreport

# 安裝依賴
pip install -r requirements.txt

# 安裝 PyTorch (根據你的 CUDA 版本)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. 下載預訓練模型

```bash
# 下載 EVA-X 權重
cd models/eva-x
wget https://hustvl.obs.cn-east-3.myhuaweicloud.com/eva-x/eva_x_small_patch16.pth

# 下載 Llama 3.2 (需要 Hugging Face token)
cd ../..
python scripts/download_models.py --token YOUR_HF_TOKEN
```

### 3. 準備數據

```bash
# 從 Kaggle 下載 MIMIC-CXR 數據集
kaggle datasets download -d simhadrisadaram/cxr-data

# 整理數據
python scripts/prepare_data.py
```

### 4. 訓練模型

```bash
# 使用默認配置訓練
python train.py --config configs/config.yaml

# 使用 wandb 監控訓練過程
python train.py --config configs/config.yaml --use_wandb
```

### 5. 推論測試

```bash
# 單張圖片推論
python inference.py --image_path ./test_images/sample.jpg --checkpoint ./checkpoints/best_model.pt

# 評估測試集
python inference.py --mode evaluate --checkpoint ./checkpoints/best_model.pt
```

## 📁 專案結構

```
xray_report_project/
├── models/                      # 模型定義
│   ├── eva_encoder.py          # EVA-X 視覺編碼器
│   ├── projector.py            # 多模態投影層
│   └── medical_report_model.py # 完整模型
├── data/                        # 數據處理
│   ├── dataset.py              # Dataset 類
│   ├── mimic_train.csv         # 訓練數據
│   ├── mimic_val.csv           # 驗證數據
│   └── mimic_test.csv          # 測試數據
├── scripts/                     # 工具腳本
│   ├── download_models.py      # 下載預訓練模型
│   └── prepare_data.py         # 數據預處理
├── configs/                     # 配置文件
│   └── config.yaml             # 主配置
├── checkpoints/                 # 模型檢查點
├── notebooks/                   # Jupyter notebooks
├── train.py                     # 訓練腳本
├── inference.py                 # 推論腳本
├── requirements.txt             # 依賴列表
└── README.md                    # 本文件
```

## 💻 硬體需求

### 最低配置
- GPU: NVIDIA RTX 3060 (12GB VRAM)
- RAM: 16GB
- Storage: 50GB

### 推薦配置
- GPU: NVIDIA RTX 4090 (24GB VRAM) ✅
- RAM: 32GB ✅
- Storage: 100GB

## 📊 性能指標

在 MIMIC-CXR 測試集上的預期效能:

| 指標 | 分數 |
|------|------|
| ROUGE-1 | 0.35+ |
| ROUGE-2 | 0.20+ |
| ROUGE-L | 0.30+ |
| BLEU | 0.25+ |

## 🔧 配置說明

### 模型配置

編輯 `configs/config.yaml`:

```yaml
model:
  eva:
    model_name: "eva_x_small"  # 或 "eva_x_base"
  llm:
    model_name: "meta-llama/Llama-3.2-3B-Instruct"  # 或 "Llama-3.2-1B-Instruct"
    use_lora: true
```

### 訓練配置

```yaml
training:
  batch_size: 8        # 根據 GPU 記憶體調整
  num_epochs: 10
  learning_rate: 2e-5
```

## 📖 使用範例

### Python API

```python
from models.medical_report_model import MedicalReportGenerator
from PIL import Image

# 載入模型
model = MedicalReportGenerator(
    eva_model_name='eva_x_small',
    eva_pretrained_path='./models/eva-x/eva_x_small_patch16.pth',
    llm_model_name='meta-llama/Llama-3.2-3B-Instruct',
    use_lora=True
)

# 載入檢查點
checkpoint = torch.load('./checkpoints/best_model.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 生成報告
image = Image.open('chest_xray.jpg')
report = model.generate_report(image)
print(report)
```

### 命令行工具

```bash
# 基本推論
python inference.py --image chest_xray.jpg

# 批量處理
python inference.py --image_dir ./xray_images/ --output_dir ./reports/

# 自定義 prompt
python inference.py --image chest_xray.jpg --prompt "Provide a detailed radiology report:"
```

## 🎯 優化建議

### 記憶體優化
1. 降低 batch size
2. 使用 gradient checkpointing
3. 選擇 Llama 3.2 1B 代替 3B

### 提升準確度
1. 增加訓練數據
2. 延長訓練時間
3. Fine-tune EVA-X encoder (取消凍結)
4. 使用更大的 EVA-X-Base

### 加速推論
1. 使用 TensorRT
2. 模型量化 (INT8/FP16)
3. 批量推論

## 🐛 疑難排解

### CUDA Out of Memory
```python
# 解決方案 1: 降低 batch size
batch_size = 4  # 從 8 降到 4

# 解決方案 2: 使用更小的模型
model_name = "meta-llama/Llama-3.2-1B-Instruct"

# 解決方案 3: 啟用 gradient checkpointing
model.gradient_checkpointing_enable()
```

### 訓練太慢
```python
# 使用混合精度訓練 (已默認啟用)
use_amp = True

# 減少數據集大小 (用於測試)
train_df = train_df.sample(n=1000)

# 增加 num_workers
num_workers = 8
```

## 📚 參考資料

- [EVA-X Paper](https://arxiv.org/abs/2405.05237)
- [EVA-X GitHub](https://github.com/hustvl/EVA-X)
- [Llama 3.2 Documentation](https://ai.meta.com/llama/)
- [MIMIC-CXR Dataset](https://physionet.org/content/mimic-cxr/)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)

## 📄 授權

本專案基於 MIT License。

## 🤝 貢獻

歡迎提交 Issue 和 Pull Request！

## 📧 聯繫

如有問題，請提交 Issue 或通過 email 聯繫。

---

**注意**: 本系統僅供研究和教育用途，不應用於實際臨床診斷。

# 🚀 快速啟動指南

這份指南將幫助你在 30 分鐘內完成環境設置並開始訓練！

## ✅ 前置檢查清單

在開始之前，確保你有：

- [ ] **NVIDIA GPU** (建議 RTX 4090 24GB)
- [ ] **Windows 11** 系統
- [ ] **32GB RAM**
- [ ] **至少 100GB 可用磁碟空間**
- [ ] **穩定的網路連接** (用於下載模型)
- [ ] **Kaggle 帳號** (用於下載數據集)
- [ ] **Hugging Face 帳號** (用於下載 Llama 模型)

---

## 📝 Step 1: 環境設置 (5 分鐘)

### 1.1 安裝 Anaconda

如果還沒安裝 Anaconda，請從 [這裡](https://www.anaconda.com/download) 下載安裝。

### 1.2 建立虛擬環境

打開 Anaconda Prompt，執行：

```bash
# 建立環境
conda create -n medreport python=3.10 -y
conda activate medreport

# 驗證 Python 版本
python --version  # 應該顯示 Python 3.10.x
```

### 1.3 安裝 PyTorch

```bash
# 安裝 PyTorch (CUDA 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 驗證 GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')"
```

應該看到:
```
CUDA available: True
GPU: NVIDIA GeForce RTX 4090
```

### 1.4 安裝其他依賴

```bash
# 進入專案目錄
cd xray_report_project

# 安裝所有依賴
pip install -r requirements.txt
```

---

## 🗂️ Step 2: 準備數據 (10 分鐘)

### 2.1 設置 Kaggle API

1. 登入 [Kaggle](https://www.kaggle.com/)
2. 進入 Account → API → Create New API Token
3. 下載 `kaggle.json` 文件
4. 將文件放到：
   - Windows: `C:\Users\<你的用戶名>\.kaggle\kaggle.json`

### 2.2 下載數據集

```bash
# 使用腳本自動下載
python scripts/prepare_data.py --download_kaggle --output_dir ./data

# 或手動下載:
# 1. 訪問 https://www.kaggle.com/datasets/simhadrisadaram/cxr-data
# 2. 點擊 Download
# 3. 解壓到 ./data/ 目錄
```

### 2.3 處理數據

```bash
# 自動劃分訓練/驗證/測試集
python scripts/prepare_data.py \
    --input_csv ./data/mimic_cxr_data.csv \
    --output_dir ./data \
    --verify_images
```

完成後你會看到：
```
✓ Dataset preparation completed!
  Training set:   XXXXX samples (70.0%)
  Validation set: XXXXX samples (15.0%)
  Test set:       XXXXX samples (15.0%)
```

---

## 🤖 Step 3: 下載模型 (10 分鐘)

### 3.1 獲取 Hugging Face Token

1. 登入 [Hugging Face](https://huggingface.co/)
2. 訪問 [Settings → Tokens](https://huggingface.co/settings/tokens)
3. 創建新 token (需要 'read' 權限)
4. **重要**: 訪問 [Llama 3.2](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) 並接受授權

### 3.2 下載 EVA-X 和 Llama

```bash
# 下載兩個模型 (EVA-X Small + Llama 3.2 3B)
python scripts/download_models.py \
    --token YOUR_HUGGINGFACE_TOKEN \
    --eva_size small \
    --llama_model meta-llama/Llama-3.2-3B-Instruct

# 如果記憶體有限，可以用 1B 模型:
python scripts/download_models.py \
    --token YOUR_HUGGINGFACE_TOKEN \
    --eva_size small \
    --llama_model meta-llama/Llama-3.2-1B-Instruct
```

完成後你應該看到：
```
✓ All downloads completed successfully!
```

---

## 🎓 Step 4: 開始訓練 (5 分鐘設置)

### 4.1 檢查配置

編輯 `configs/config.yaml`，確認設置：

```yaml
model:
  eva:
    model_name: "eva_x_small"
    pretrained_path: "./models/eva-x/eva_x_small_patch16.pth"
  llm:
    model_name: "meta-llama/Llama-3.2-3B-Instruct"

training:
  batch_size: 8  # 如果記憶體不足，改成 4
  num_epochs: 10
  learning_rate: 2e-5
```

### 4.2 開始訓練

```bash
# 基本訓練
python train.py --config configs/config.yaml

# 使用 wandb 監控 (可選)
python train.py --config configs/config.yaml --use_wandb
```

### 4.3 監控訓練

訓練開始後，你會看到：

```
Epoch 1/10
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
loss: 2.3456 | avg_loss: 2.4123 | lr: 2.00e-05

✓ Saved best model (val_loss: 2.1234)
```

**預期訓練時間** (RTX 4090):
- Epoch 1: ~1-2 小時 (取決於數據集大小)
- Total (10 epochs): ~10-20 小時

---

## 🧪 Step 5: 測試模型

### 5.1 單張圖片推論

```bash
# 生成報告
python inference.py \
    --mode infer \
    --image_path ./test_images/sample_xray.jpg \
    --checkpoint ./checkpoints/best_model.pt
```

### 5.2 評估測試集

```bash
# 計算指標
python inference.py \
    --mode evaluate \
    --checkpoint ./checkpoints/best_model.pt
```

你會看到類似的結果：
```
Test Set Metrics:
rouge1: 0.3521
rouge2: 0.2134
rougeL: 0.3012
bleu: 0.2543
```

---

## 🎯 快速問題排除

### GPU 記憶體不足

**錯誤**: `CUDA out of memory`

**解決方案**:
```yaml
# 編輯 configs/config.yaml
training:
  batch_size: 4  # 從 8 降到 4 或 2
```

或使用更小的模型：
```yaml
model:
  llm:
    model_name: "meta-llama/Llama-3.2-1B-Instruct"  # 改用 1B
```

### 訓練太慢

**解決方案 1**: 使用數據子集測試
```python
# 在 scripts/prepare_data.py 中
df = df.sample(n=5000)  # 只用 5000 樣本測試
```

**解決方案 2**: 減少 epochs
```yaml
training:
  num_epochs: 3  # 從 10 降到 3
```

### 下載模型失敗

**Llama 下載失敗**:
1. 確認已接受 Llama 授權
2. 檢查 token 權限
3. 嘗試重新生成 token

**EVA-X 下載失敗**:
1. 檢查網路連接
2. 手動下載: [EVA-X Weights](https://github.com/hustvl/EVA-X#model-zoo)
3. 放到 `./models/eva-x/` 目錄

---

## 📊 預期結果

### 記憶體使用 (RTX 4090)

| 組件 | VRAM |
|------|------|
| EVA-X Small | ~0.5 GB |
| Llama 3.2 3B (LoRA) | ~2 GB |
| Batch Data (BS=8) | ~2 GB |
| **Total** | **~5-6 GB** ✅ |

### 性能指標 (10 epochs)

| 指標 | 預期值 |
|------|--------|
| ROUGE-1 | 0.30-0.40 |
| ROUGE-2 | 0.18-0.25 |
| ROUGE-L | 0.28-0.35 |
| BLEU | 0.22-0.30 |

---

## 🎉 成功檢查點

完成以下步驟表示設置成功：

- [ ] ✅ GPU 可用且可被 PyTorch 識別
- [ ] ✅ 數據集已下載並處理
- [ ] ✅ EVA-X 和 Llama 模型已下載
- [ ] ✅ 訓練腳本可以運行（至少完成 1 個 epoch）
- [ ] ✅ 可以生成測試報告

---

## 📚 下一步

完成基本訓練後，你可以：

1. **優化模型**
   - 調整超參數
   - 嘗試不同的 prompt templates
   - 增加訓練數據

2. **部署應用**
   - 建立 REST API
   - 創建 Web 界面
   - 優化推論速度

3. **擴展功能**
   - 支持多視角 (PA + Lateral)
   - 添加疾病分類
   - 整合醫學知識庫

---

## 💬 需要幫助？

如果遇到問題：

1. 檢查 [README.md](README.md) 的疑難排解章節
2. 查看詳細文檔 [chest_xray_report_generation_plan.md](chest_xray_report_generation_plan.md)
3. 提交 Issue 到 GitHub

---

**祝你實作順利！🚀**

# 胸部 X 光醫療報告生成系統 - 完整實作計畫

## 📋 專案概述

使用 EVA-CLIP 模型提取 X 光片特徵，結合 Llama 3.2 (1B/3B) 生成醫療報告的完整系統。

### 硬體配置
- **GPU**: NVIDIA RTX 4090 (24GB VRAM)
- **RAM**: 32GB
- **OS**: Windows 11
- **框架**: PyTorch

### 數據集
- **來源**: MIMIC-CXR Dataset (Kaggle)
- **內容**: 胸部 X 光片 + 醫療報告文字
- **欄位**: 
  - subject_id
  - image (PA/Lateral 視角)
  - text (原始報告)
  - text_augment (增強報告)

---

## 🏗️ 系統架構

```
┌─────────────────┐
│   X-ray Image   │
│   (PA/Lateral)  │
└────────┬────────┘
         │
         ▼
┌─────────────────────────┐
│   EVA-CLIP Encoder      │
│   (Vision Transformer)  │
│   - EVA-X-Small (22M)   │
│   - EVA-X-Base (86M)    │
└────────┬────────────────┘
         │
         │ Visual Features (768/1024 dim)
         ▼
┌─────────────────────────┐
│   Multimodal Projector  │
│   (Linear/MLP layers)   │
└────────┬────────────────┘
         │
         │ Projected Features
         ▼
┌─────────────────────────┐
│   Llama 3.2 (1B/3B)     │
│   Language Model        │
│   - LoRA Fine-tuning    │
└────────┬────────────────┘
         │
         ▼
┌─────────────────────────┐
│   Medical Report        │
│   (Text Output)         │
└─────────────────────────┘
```

### 關鍵決策說明

1. **EVA-CLIP vs EVA-X**:
   - 根據最新研究，EVA-X 是專門為醫學 X 光設計的
   - EVA-X-Small (22M) 或 EVA-X-Base (86M) 適合你的 GPU
   - 已在 MIMIC-CXR 等數據集上預訓練

2. **Llama 模型選擇**:
   - **Llama 3.2 1B**: ~2-3GB VRAM (推薦用於原型開發)
   - **Llama 3.2 3B**: ~6-7GB VRAM (推薦用於生產環境)
   - 兩者都支持 128K context length
   - 使用 LoRA 微調可大幅減少記憶體需求

3. **記憶體預估**:
   ```
   EVA-X-Small:     ~500MB
   Llama 3.2 3B:    ~6GB (full) / ~2GB (LoRA)
   Projector:       ~50MB
   Batch data:      ~2GB
   ─────────────────────────────
   Total:           ~8-9GB VRAM ✅ (4090 可輕鬆運行)
   ```

---

## 📦 環境設置

### 1. 建立虛擬環境

```bash
# 建立 conda 環境
conda create -n medreport python=3.10
conda activate medreport

# 安裝 PyTorch (CUDA 12.1)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 2. 安裝必要套件

```bash
pip install transformers==4.45.0
pip install accelerate==0.34.0
pip install bitsandbytes==0.43.0
pip install peft==0.12.0  # LoRA
pip install datasets==2.19.0
pip install pillow==10.3.0
pip install pandas==2.2.2
pip install numpy==1.26.4
pip install tqdm==4.66.0
pip install timm==0.9.16  # EVA model
pip install einops==0.7.0
pip install scikit-learn==1.4.0

# 評估指標
pip install rouge-score==0.1.2
pip install nltk==3.8.1
pip install bert-score==0.3.13
```

### 3. 下載預訓練模型

```python
# download_models.py
import os
from huggingface_hub import snapshot_download

# 下載 Llama 3.2 3B
print("下載 Llama 3.2 3B...")
snapshot_download(
    repo_id="meta-llama/Llama-3.2-3B-Instruct",
    local_dir="./models/llama-3.2-3b",
    token="YOUR_HF_TOKEN"  # 需要在 Hugging Face 申請 token
)

# 下載 EVA-X 權重
print("下載 EVA-X 模型...")
# 從 https://github.com/hustvl/EVA-X 下載預訓練權重
# 或使用以下命令
os.system("wget https://hustvl.obs.cn-east-3.myhuaweicloud.com/eva-x/eva_x_small_patch16.pth -P ./models/eva-x/")
```

---

## 💻 核心代碼實作

### 1. EVA-X 特徵提取器

```python
# models/eva_encoder.py
import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer
import timm

class EVAXEncoder(nn.Module):
    """EVA-X Vision Encoder for X-ray images"""
    
    def __init__(self, model_name='eva_x_small', pretrained_path=None):
        super().__init__()
        
        if model_name == 'eva_x_small':
            # EVA-X Small: 22M parameters
            self.encoder = timm.create_model(
                'vit_small_patch16_224',
                pretrained=False,
                num_classes=0  # Remove classification head
            )
            self.hidden_dim = 384
        elif model_name == 'eva_x_base':
            # EVA-X Base: 86M parameters
            self.encoder = timm.create_model(
                'vit_base_patch16_224',
                pretrained=False,
                num_classes=0
            )
            self.hidden_dim = 768
        
        # 載入 EVA-X 預訓練權重
        if pretrained_path:
            checkpoint = torch.load(pretrained_path, map_location='cpu')
            self.encoder.load_state_dict(checkpoint['model'], strict=False)
            print(f"Loaded EVA-X weights from {pretrained_path}")
    
    def forward(self, images):
        """
        Args:
            images: (B, 3, 224, 224)
        Returns:
            features: (B, hidden_dim)
        """
        features = self.encoder(images)
        return features
    
    @property
    def output_dim(self):
        return self.hidden_dim

# 測試代碼
if __name__ == "__main__":
    model = EVAXEncoder(
        model_name='eva_x_small',
        pretrained_path='./models/eva-x/eva_x_small_patch16.pth'
    )
    model.eval()
    
    dummy_input = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"Output shape: {output.shape}")  # [2, 384]
```

### 2. 多模態投影層

```python
# models/projector.py
import torch
import torch.nn as nn

class MultiModalProjector(nn.Module):
    """Project vision features to LLM embedding space"""
    
    def __init__(self, vision_dim, llm_dim, num_layers=2):
        super().__init__()
        
        layers = []
        current_dim = vision_dim
        
        for i in range(num_layers - 1):
            hidden_dim = (vision_dim + llm_dim) // 2
            layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1)
            ])
            current_dim = hidden_dim
        
        # 最後一層映射到 LLM dimension
        layers.append(nn.Linear(current_dim, llm_dim))
        
        self.projector = nn.Sequential(*layers)
    
    def forward(self, vision_features):
        """
        Args:
            vision_features: (B, vision_dim)
        Returns:
            projected_features: (B, llm_dim)
        """
        return self.projector(vision_features)

# 測試
if __name__ == "__main__":
    projector = MultiModalProjector(
        vision_dim=384,  # EVA-X Small
        llm_dim=2048,    # Llama 3.2 3B embedding dim
        num_layers=2
    )
    
    dummy_vision = torch.randn(2, 384)
    output = projector(dummy_vision)
    print(f"Projected shape: {output.shape}")  # [2, 2048]
```

### 3. 完整模型整合

```python
# models/medical_report_model.py
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

class MedicalReportGenerator(nn.Module):
    """Complete X-ray to Medical Report Generation Model"""
    
    def __init__(self, 
                 eva_model_name='eva_x_small',
                 eva_pretrained_path=None,
                 llm_model_name='meta-llama/Llama-3.2-3B-Instruct',
                 use_lora=True):
        super().__init__()
        
        # 1. Vision Encoder (EVA-X)
        from models.eva_encoder import EVAXEncoder
        self.vision_encoder = EVAXEncoder(
            model_name=eva_model_name,
            pretrained_path=eva_pretrained_path
        )
        
        # 2. Language Model (Llama 3.2)
        self.tokenizer = AutoTokenizer.from_pretrained(
            llm_model_name,
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.llm = AutoModelForCausalLM.from_pretrained(
            llm_model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        
        # 3. LoRA Configuration (節省記憶體)
        if use_lora:
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=16,  # LoRA rank
                lora_alpha=32,
                lora_dropout=0.1,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                bias="none"
            )
            self.llm = get_peft_model(self.llm, lora_config)
            self.llm.print_trainable_parameters()
        
        # 4. Multimodal Projector
        from models.projector import MultiModalProjector
        llm_hidden_size = self.llm.config.hidden_size
        self.projector = MultiModalProjector(
            vision_dim=self.vision_encoder.output_dim,
            llm_dim=llm_hidden_size,
            num_layers=2
        )
        
        # 5. Special tokens for vision features
        self.vision_start_token = "<vision>"
        self.vision_end_token = "</vision>"
        
        # 凍結 vision encoder (只訓練 projector 和 LLM)
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
    
    def forward(self, images, text_input_ids, text_attention_mask, labels=None):
        """
        Args:
            images: (B, 3, H, W)
            text_input_ids: (B, L)
            text_attention_mask: (B, L)
            labels: (B, L) for training
        Returns:
            loss or generated_ids
        """
        batch_size = images.shape[0]
        
        # 1. Extract vision features
        with torch.no_grad():
            vision_features = self.vision_encoder(images)  # (B, vision_dim)
        
        # 2. Project to LLM space
        vision_embeds = self.projector(vision_features)  # (B, llm_dim)
        vision_embeds = vision_embeds.unsqueeze(1)  # (B, 1, llm_dim)
        
        # 3. Get text embeddings
        text_embeds = self.llm.get_input_embeddings()(text_input_ids)  # (B, L, llm_dim)
        
        # 4. Concatenate vision and text embeddings
        # [vision_token] + text
        inputs_embeds = torch.cat([vision_embeds, text_embeds], dim=1)  # (B, 1+L, llm_dim)
        
        # 5. Adjust attention mask
        vision_attention_mask = torch.ones(
            batch_size, 1, 
            dtype=text_attention_mask.dtype, 
            device=text_attention_mask.device
        )
        attention_mask = torch.cat([vision_attention_mask, text_attention_mask], dim=1)
        
        # 6. Forward through LLM
        if labels is not None:
            # Training mode
            # Adjust labels for vision token
            labels = torch.cat([
                torch.full((batch_size, 1), -100, dtype=labels.dtype, device=labels.device),
                labels
            ], dim=1)
            
            outputs = self.llm(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                labels=labels,
                return_dict=True
            )
            return outputs.loss
        else:
            # Generation mode
            outputs = self.llm.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
            return outputs
    
    def generate_report(self, image, prompt="Generate a detailed medical report for this chest X-ray:"):
        """
        Generate medical report from X-ray image
        
        Args:
            image: PIL Image or torch.Tensor (3, H, W)
            prompt: str, instruction prompt
        Returns:
            report: str
        """
        self.eval()
        
        # Prepare image
        if isinstance(image, torch.Tensor):
            if image.dim() == 3:
                image = image.unsqueeze(0)  # Add batch dim
        else:
            from torchvision import transforms
            transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
            image = transform(image).unsqueeze(0)
        
        # Prepare text
        text = f"{prompt}"
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )
        
        # Move to device
        device = next(self.llm.parameters()).device
        image = image.to(device)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            generated_ids = self.forward(
                images=image,
                text_input_ids=inputs['input_ids'],
                text_attention_mask=inputs['attention_mask'],
                labels=None
            )
        
        # Decode
        report = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        
        # Remove prompt from output
        report = report.replace(prompt, "").strip()
        
        return report
```

### 4. 數據處理

```python
# data/dataset.py
import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class MIMICCXRDataset(Dataset):
    """MIMIC-CXR Dataset for Medical Report Generation"""
    
    def __init__(self, 
                 csv_path,
                 image_root_dir,
                 tokenizer,
                 max_length=512,
                 image_size=224,
                 split='train'):
        """
        Args:
            csv_path: path to CSV file
            image_root_dir: root directory containing images
            tokenizer: Llama tokenizer
            max_length: max sequence length
            image_size: resize image to this size
            split: 'train', 'val', or 'test'
        """
        self.df = pd.read_csv(csv_path)
        self.image_root_dir = image_root_dir
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.split = split
        
        # Image transforms
        if split == 'train':
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        
        # 過濾掉缺失數據
        self.df = self.df.dropna(subset=['PA', 'text'])
        print(f"Loaded {len(self.df)} samples for {split}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 1. Load image (PA view)
        image_path = os.path.join(self.image_root_dir, row['PA'])
        try:
            image = Image.open(image_path).convert('RGB')
            image = self.transform(image)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a blank image if loading fails
            image = torch.zeros(3, 224, 224)
        
        # 2. Prepare text (medical report)
        report_text = str(row['text'])
        
        # 3. Create instruction prompt
        instruction = "Generate a detailed medical report for this chest X-ray:"
        full_text = f"{instruction}\n{report_text}"
        
        # 4. Tokenize
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # 5. Prepare labels (for training)
        labels = encoding['input_ids'].clone()
        # Mask instruction part (don't compute loss on instruction)
        instruction_tokens = self.tokenizer(
            instruction,
            add_special_tokens=False
        )['input_ids']
        labels[0, :len(instruction_tokens)] = -100
        
        return {
            'image': image,
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': labels.squeeze(0),
            'raw_text': report_text
        }

# 資料加載函數
def create_dataloaders(
    train_csv,
    val_csv,
    test_csv,
    image_root_dir,
    tokenizer,
    batch_size=4,
    num_workers=4
):
    """Create train, val, test dataloaders"""
    
    train_dataset = MIMICCXRDataset(
        csv_path=train_csv,
        image_root_dir=image_root_dir,
        tokenizer=tokenizer,
        split='train'
    )
    
    val_dataset = MIMICCXRDataset(
        csv_path=val_csv,
        image_root_dir=image_root_dir,
        tokenizer=tokenizer,
        split='val'
    )
    
    test_dataset = MIMICCXRDataset(
        csv_path=test_csv,
        image_root_dir=image_root_dir,
        tokenizer=tokenizer,
        split='test'
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
```

### 5. 訓練腳本

```python
# train.py
import os
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
import wandb
from transformers import get_linear_schedule_with_warmup

from models.medical_report_model import MedicalReportGenerator
from data.dataset import create_dataloaders

class Trainer:
    def __init__(self, 
                 model,
                 train_loader,
                 val_loader,
                 config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # 優化器 (只訓練 projector 和 LLM)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # 學習率調度器
        total_steps = len(train_loader) * config['num_epochs']
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=int(0.1 * total_steps),
            num_training_steps=total_steps
        )
        
        # Mixed precision training
        self.scaler = GradScaler()
        
        # Wandb logging
        if config.get('use_wandb', False):
            wandb.init(project="xray-report-generation", config=config)
    
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move to device
            images = batch['image'].cuda()
            input_ids = batch['input_ids'].cuda()
            attention_mask = batch['attention_mask'].cuda()
            labels = batch['labels'].cuda()
            
            # Forward pass with mixed precision
            with autocast():
                loss = self.model(
                    images=images,
                    text_input_ids=input_ids,
                    text_attention_mask=attention_mask,
                    labels=labels
                )
            
            # Backward pass
            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            
            # Logging
            total_loss += loss.item()
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{total_loss/(batch_idx+1):.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.2e}"
            })
            
            if self.config.get('use_wandb', False) and batch_idx % 10 == 0:
                wandb.log({
                    'train_loss': loss.item(),
                    'learning_rate': self.scheduler.get_last_lr()[0],
                    'epoch': epoch
                })
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def validate(self, epoch):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                images = batch['image'].cuda()
                input_ids = batch['input_ids'].cuda()
                attention_mask = batch['attention_mask'].cuda()
                labels = batch['labels'].cuda()
                
                with autocast():
                    loss = self.model(
                        images=images,
                        text_input_ids=input_ids,
                        text_attention_mask=attention_mask,
                        labels=labels
                    )
                
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        
        if self.config.get('use_wandb', False):
            wandb.log({
                'val_loss': avg_loss,
                'epoch': epoch
            })
        
        return avg_loss
    
    def train(self):
        best_val_loss = float('inf')
        
        for epoch in range(self.config['num_epochs']):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch+1}/{self.config['num_epochs']}")
            print(f"{'='*50}")
            
            # Train
            train_loss = self.train_epoch(epoch)
            print(f"Train Loss: {train_loss:.4f}")
            
            # Validate
            val_loss = self.validate(epoch)
            print(f"Val Loss: {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(
                    epoch=epoch,
                    val_loss=val_loss,
                    is_best=True
                )
                print(f"✓ Saved best model (val_loss: {val_loss:.4f})")
            
            # Save periodic checkpoint
            if (epoch + 1) % self.config['save_every'] == 0:
                self.save_checkpoint(
                    epoch=epoch,
                    val_loss=val_loss,
                    is_best=False
                )
        
        if self.config.get('use_wandb', False):
            wandb.finish()
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'config': self.config
        }
        
        save_dir = self.config['save_dir']
        os.makedirs(save_dir, exist_ok=True)
        
        if is_best:
            save_path = os.path.join(save_dir, 'best_model.pt')
        else:
            save_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pt')
        
        torch.save(checkpoint, save_path)

# Main training script
def main():
    # Configuration
    config = {
        'eva_model_name': 'eva_x_small',
        'eva_pretrained_path': './models/eva-x/eva_x_small_patch16.pth',
        'llm_model_name': 'meta-llama/Llama-3.2-3B-Instruct',
        'use_lora': True,
        
        'train_csv': './data/mimic_train.csv',
        'val_csv': './data/mimic_val.csv',
        'test_csv': './data/mimic_test.csv',
        'image_root_dir': './data/mimic_images/',
        
        'batch_size': 8,
        'num_epochs': 10,
        'learning_rate': 2e-5,
        'weight_decay': 0.01,
        'save_every': 2,
        'save_dir': './checkpoints',
        
        'use_wandb': False,
        'num_workers': 4
    }
    
    # Initialize model
    print("Initializing model...")
    model = MedicalReportGenerator(
        eva_model_name=config['eva_model_name'],
        eva_pretrained_path=config['eva_pretrained_path'],
        llm_model_name=config['llm_model_name'],
        use_lora=config['use_lora']
    )
    
    # Create dataloaders
    print("Loading data...")
    train_loader, val_loader, test_loader = create_dataloaders(
        train_csv=config['train_csv'],
        val_csv=config['val_csv'],
        test_csv=config['test_csv'],
        image_root_dir=config['image_root_dir'],
        tokenizer=model.tokenizer,
        batch_size=config['batch_size'],
        num_workers=config['num_workers']
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )
    
    # Start training
    print("\nStarting training...")
    trainer.train()
    
    print("\n✓ Training completed!")

if __name__ == "__main__":
    main()
```

### 6. 推論與評估

```python
# inference.py
import torch
from PIL import Image
from models.medical_report_model import MedicalReportGenerator
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import nltk
nltk.download('punkt')

class MedicalReportEvaluator:
    """Evaluate generated medical reports"""
    
    def __init__(self, model_path, config):
        # Load model
        self.model = MedicalReportGenerator(
            eva_model_name=config['eva_model_name'],
            eva_pretrained_path=config['eva_pretrained_path'],
            llm_model_name=config['llm_model_name'],
            use_lora=config['use_lora']
        )
        
        # Load checkpoint
        checkpoint = torch.load(model_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.model.cuda()
        
        # Initialize scorers
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )
    
    def generate_report(self, image_path):
        """Generate report from image path"""
        image = Image.open(image_path).convert('RGB')
        report = self.model.generate_report(image)
        return report
    
    def calculate_metrics(self, generated_report, reference_report):
        """Calculate evaluation metrics"""
        # ROUGE scores
        rouge_scores = self.rouge_scorer.score(reference_report, generated_report)
        
        # BLEU score
        reference_tokens = nltk.word_tokenize(reference_report.lower())
        generated_tokens = nltk.word_tokenize(generated_report.lower())
        smoothie = SmoothingFunction().method4
        bleu_score = sentence_bleu(
            [reference_tokens],
            generated_tokens,
            smoothing_function=smoothie
        )
        
        return {
            'rouge1_f': rouge_scores['rouge1'].fmeasure,
            'rouge2_f': rouge_scores['rouge2'].fmeasure,
            'rougeL_f': rouge_scores['rougeL'].fmeasure,
            'bleu': bleu_score
        }
    
    def evaluate_dataset(self, test_loader):
        """Evaluate on entire test set"""
        all_metrics = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                images = batch['image'].cuda()
                reference_reports = batch['raw_text']
                
                for i in range(len(images)):
                    # Generate report
                    generated_report = self.model.generate_report(
                        images[i],
                        prompt="Generate a detailed medical report for this chest X-ray:"
                    )
                    
                    # Calculate metrics
                    metrics = self.calculate_metrics(
                        generated_report,
                        reference_reports[i]
                    )
                    all_metrics.append(metrics)
        
        # Average metrics
        avg_metrics = {
            key: sum(m[key] for m in all_metrics) / len(all_metrics)
            for key in all_metrics[0].keys()
        }
        
        return avg_metrics

# 使用範例
def main():
    config = {
        'eva_model_name': 'eva_x_small',
        'eva_pretrained_path': './models/eva-x/eva_x_small_patch16.pth',
        'llm_model_name': 'meta-llama/Llama-3.2-3B-Instruct',
        'use_lora': True
    }
    
    # Initialize evaluator
    evaluator = MedicalReportEvaluator(
        model_path='./checkpoints/best_model.pt',
        config=config
    )
    
    # 單張圖片推論
    image_path = './test_images/sample_xray.jpg'
    report = evaluator.generate_report(image_path)
    print(f"Generated Report:\n{report}")
    
    # 評估整個測試集
    from data.dataset import create_dataloaders
    _, _, test_loader = create_dataloaders(
        train_csv='./data/mimic_train.csv',
        val_csv='./data/mimic_val.csv',
        test_csv='./data/mimic_test.csv',
        image_root_dir='./data/mimic_images/',
        tokenizer=evaluator.model.tokenizer,
        batch_size=4,
        num_workers=4
    )
    
    avg_metrics = evaluator.evaluate_dataset(test_loader)
    print("\nTest Set Metrics:")
    for metric_name, value in avg_metrics.items():
        print(f"{metric_name}: {value:.4f}")

if __name__ == "__main__":
    main()
```

---

## 🚀 完整執行流程

### Step 1: 準備數據

```bash
# 1. 從 Kaggle 下載 MIMIC-CXR 數據集
kaggle datasets download -d simhadrisadaram/cxr-data

# 2. 解壓縮
unzip cxr-data.zip -d ./data/

# 3. 整理數據結構
python scripts/prepare_data.py
```

```python
# scripts/prepare_data.py
import pandas as pd
import os
from sklearn.model_selection import train_test_split

# 讀取原始數據
df = pd.read_csv('./data/mimic_cxr_data.csv')

# 劃分訓練/驗證/測試集
train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

# 保存
train_df.to_csv('./data/mimic_train.csv', index=False)
val_df.to_csv('./data/mimic_val.csv', index=False)
test_df.to_csv('./data/mimic_test.csv', index=False)

print(f"Train: {len(train_df)}")
print(f"Val: {len(val_df)}")
print(f"Test: {len(test_df)}")
```

### Step 2: 下載預訓練模型

```bash
# 1. 下載 EVA-X 權重
wget https://hustvl.obs.cn-east-3.myhuaweicloud.com/eva-x/eva_x_small_patch16.pth -P ./models/eva-x/

# 2. 下載 Llama 3.2 (需要 Hugging Face token)
python download_models.py
```

### Step 3: 訓練模型

```bash
# 開始訓練
python train.py

# 使用 wandb 監控 (可選)
python train.py --use_wandb
```

### Step 4: 評估和推論

```bash
# 評估測試集
python inference.py --mode evaluate

# 單張圖片推論
python inference.py --mode infer --image_path ./test.jpg
```

---

## 📊 預期效能指標

基於類似研究的結果:

| 指標 | 目標值 | 說明 |
|------|--------|------|
| ROUGE-1 | > 0.35 | 單詞級別重疊 |
| ROUGE-2 | > 0.20 | 雙詞組重疊 |
| ROUGE-L | > 0.30 | 最長公共子序列 |
| BLEU | > 0.25 | 機器翻譯常用指標 |

---

## 🔧 優化建議

### 1. 記憶體優化
- 使用 LoRA (已實作)
- Gradient checkpointing
- 調整 batch size

### 2. 性能提升
- 數據增強 (已實作基本版)
- 使用更多數據
- Fine-tune EVA-X encoder
- 嘗試 EVA-X-Base (更大但更準確)

### 3. 推論加速
- 使用 ONNX Runtime
- TensorRT 優化
- 量化 (INT8/FP16)

---

## 📚 參考資源

1. **EVA-X Paper**: https://arxiv.org/abs/2405.05237
2. **EVA-X GitHub**: https://github.com/hustvl/EVA-X
3. **Llama 3.2**: https://ai.meta.com/llama/
4. **MIMIC-CXR**: https://physionet.org/content/mimic-cxr/2.0.0/

---

## ❓ 常見問題

**Q: 記憶體不足怎麼辦?**
A: 
- 降低 batch size
- 使用 Llama 3.2 1B 代替 3B
- 啟用 gradient checkpointing

**Q: 訓練太慢?**
A: 
- 減少數據集大小 (先用子集測試)
- 減少 max_length
- 使用更少的訓練 epochs

**Q: 生成的報告品質不佳?**
A:
- 增加訓練數據
- 調整 prompt engineering
- Fine-tune 更多 epochs
- 使用更大的 Llama 模型 (3B)

---

## 📝 下一步

1. ✅ 下載並整理數據
2. ✅ 下載預訓練模型
3. ✅ 測試單個組件
4. ✅ 運行完整訓練
5. ✅ 評估和優化
6. ⬜ 部署為 API
7. ⬜ 建立 Web 界面

---

**祝你實作順利!如有問題隨時問我。🚀**

"""
Training script for Medical Report Generation
"""
import os
import yaml
import argparse
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from models.medical_report_model import MedicalReportGenerator
from data.dataset import create_dataloaders


class Trainer:
    """Trainer for Medical Report Generation"""
    
    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Optimizer
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # Learning rate scheduler
        total_steps = len(train_loader) * config['training']['num_epochs']
        warmup_steps = int(config['training']['warmup_ratio'] * total_steps)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Mixed precision
        self.scaler = GradScaler() if config['training']['use_amp'] else None
        
        # Tracking
        self.best_val_loss = float('inf')
        self.epoch = 0
        
        # Wandb
        if config['training'].get('use_wandb', False):
            import wandb
            wandb.init(
                project=config['training']['wandb_project'],
                config=config
            )
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.epoch+1}/{self.config['training']['num_epochs']}"
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move to device
            images = batch['image'].cuda()
            input_ids = batch['input_ids'].cuda()
            attention_mask = batch['attention_mask'].cuda()
            labels = batch['labels'].cuda()
            
            # Forward pass
            if self.scaler:
                with torch.amp.autocast('cuda'):
                    loss = self.model(
                        images=images,
                        text_input_ids=input_ids,
                        text_attention_mask=attention_mask,
                        labels=labels
                    )
            else:
                loss = self.model(
                    images=images,
                    text_input_ids=input_ids,
                    text_attention_mask=attention_mask,
                    labels=labels
                )
            
            # Backward pass
            self.optimizer.zero_grad()
            
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['training']['gradient_clip_norm']
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['training']['gradient_clip_norm']
                )
                self.optimizer.step()
            
            self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item()
            avg_loss = total_loss / (batch_idx + 1)
            
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{avg_loss:.4f}',
                'lr': f'{self.scheduler.get_last_lr()[0]:.2e}'
            })
            
            # Log to wandb
            if self.config['training'].get('use_wandb') and batch_idx % 10 == 0:
                import wandb
                wandb.log({
                    'train_loss': loss.item(),
                    'learning_rate': self.scheduler.get_last_lr()[0],
                    'epoch': self.epoch
                })
        
        return total_loss / len(self.train_loader)
    
    @torch.no_grad()
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        
        for batch in tqdm(self.val_loader, desc="Validating"):
            images = batch['image'].cuda()
            input_ids = batch['input_ids'].cuda()
            attention_mask = batch['attention_mask'].cuda()
            labels = batch['labels'].cuda()
            
            if self.scaler:
                with torch.amp.autocast('cuda'):
                    loss = self.model(
                        images=images,
                        text_input_ids=input_ids,
                        text_attention_mask=attention_mask,
                        labels=labels
                    )
            else:
                loss = self.model(
                    images=images,
                    text_input_ids=input_ids,
                    text_attention_mask=attention_mask,
                    labels=labels
                )
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        
        if self.config['training'].get('use_wandb'):
            import wandb
            wandb.log({'val_loss': avg_loss, 'epoch': self.epoch})
        
        return avg_loss
    
    def save_checkpoint(self, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        save_dir = self.config['training']['save_dir']
        os.makedirs(save_dir, exist_ok=True)
        
        if is_best:
            path = os.path.join(save_dir, 'best_model.pt')
            torch.save(checkpoint, path)
            print(f"  ✓ Saved best model to {path}")
        else:
            path = os.path.join(save_dir, f'checkpoint_epoch_{self.epoch+1}.pt')
            torch.save(checkpoint, path)
            print(f"  ✓ Saved checkpoint to {path}")
    
    def train(self):
        """Main training loop"""
        print("\n" + "="*60)
        print("Starting Training")
        print("="*60 + "\n")
        
        for epoch in range(self.config['training']['num_epochs']):
            self.epoch = epoch
            
            print(f"\nEpoch {epoch+1}/{self.config['training']['num_epochs']}")
            print("-" * 60)
            
            # Train
            train_loss = self.train_epoch()
            print(f"Train Loss: {train_loss:.4f}")
            
            # Validate
            val_loss = self.validate()
            print(f"Val Loss: {val_loss:.4f}")
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(is_best=True)
            
            # Save periodic checkpoint
            if (epoch + 1) % self.config['training']['save_every'] == 0:
                self.save_checkpoint(is_best=False)
        
        print("\n" + "="*60)
        print("Training Complete!")
        print(f"Best validation loss: {self.best_val_loss:.4f}")
        print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--use_wandb', action='store_true')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    if args.use_wandb:
        config['training']['use_wandb'] = True
    
    print("Configuration:")
    print(yaml.dump(config, default_flow_style=False))
    
    # Initialize model
    print("\nInitializing model...")
    model = MedicalReportGenerator(
        eva_model_name=config['model']['eva']['model_name'],
        eva_pretrained_path=config['model']['eva']['pretrained_path'],
        llm_model_path=config['model']['llm']['model_name'],
        use_lora=config['model']['llm']['use_lora'],
        lora_r=config['model']['llm']['lora_config']['r'],
        lora_alpha=config['model']['llm']['lora_config']['lora_alpha'],
        lora_dropout=config['model']['llm']['lora_config']['lora_dropout']
    )
    
    # Create dataloaders
    print("\nLoading datasets...")
    train_loader, val_loader, test_loader = create_dataloaders(
        train_csv=config['data']['train_csv'],
        val_csv=config['data']['val_csv'],
        test_csv=config['data']['test_csv'],
        image_root_dir=config['data']['image_root_dir'],
        tokenizer=model.tokenizer,
        batch_size=config['training']['batch_size'],
        num_workers=config['hardware']['num_workers']
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
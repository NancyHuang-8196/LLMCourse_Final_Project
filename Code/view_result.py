"""
View training results from checkpoints
"""
import torch
import os
import glob

def view_training_results(checkpoint_dir='./checkpoints'):
    """View training results from all checkpoints"""
    
    print("="*80)
    print("Training Results Summary")
    print("="*80)
    
    # Find all checkpoint files
    checkpoint_files = sorted(glob.glob(os.path.join(checkpoint_dir, '*.pt')))
    
    if not checkpoint_files:
        print(f"No checkpoint files found in {checkpoint_dir}")
        return
    
    print(f"\nFound {len(checkpoint_files)} checkpoint files:\n")
    
    # Header
    print(f"{'Filename':<30} {'Epoch':>6} {'Best Val Loss':>15}")
    print("-"*80)
    
    results = []
    
    # Load and display each checkpoint
    for ckpt_path in checkpoint_files:
        filename = os.path.basename(ckpt_path)
        
        try:
            # Load checkpoint (CPU only to avoid GPU memory)
            checkpoint = torch.load(ckpt_path, map_location='cpu')
            
            epoch = checkpoint.get('epoch', 'N/A')
            best_val_loss = checkpoint.get('best_val_loss', 'N/A')
            
            # Format val loss
            if isinstance(best_val_loss, (int, float)):
                val_loss_str = f"{best_val_loss:.4f}"
            else:
                val_loss_str = str(best_val_loss)
            
            print(f"{filename:<30} {epoch:>6} {val_loss_str:>15}")
            
            results.append({
                'filename': filename,
                'epoch': epoch,
                'val_loss': best_val_loss
            })
            
        except Exception as e:
            print(f"{filename:<30} Error: {e}")
    
    # Find best model
    print("\n" + "="*80)
    
    valid_results = [r for r in results if isinstance(r['val_loss'], (int, float))]
    
    if valid_results:
        best_result = min(valid_results, key=lambda x: x['val_loss'])
        print(f"Best Model: {best_result['filename']}")
        print(f"  Epoch: {best_result['epoch']}")
        print(f"  Validation Loss: {best_result['val_loss']:.4f}")
    
    print("="*80)
    
    # Show model size
    best_model_path = os.path.join(checkpoint_dir, 'best_model.pt')
    if os.path.exists(best_model_path):
        size_mb = os.path.getsize(best_model_path) / (1024 * 1024)
        print(f"\nBest model file size: {size_mb:.2f} MB")
    
    print("\n" + "="*80)
    print("Next Steps:")
    print("="*80)
    print("1. Evaluate on test set:")
    print("   python inference.py --checkpoint ./checkpoints/best_model.pt --mode evaluate")
    print()
    print("2. Generate report for a single image:")
    print("   python inference.py --checkpoint ./checkpoints/best_model.pt --mode infer --image_path <path>")
    print()
    print("3. Batch generate reports:")
    print("   python inference.py --checkpoint ./checkpoints/best_model.pt --mode infer --image_dir <dir>")
    print("="*80)


if __name__ == "__main__":
    import sys
    
    checkpoint_dir = sys.argv[1] if len(sys.argv) > 1 else './checkpoints'
    view_training_results(checkpoint_dir)
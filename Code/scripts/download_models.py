"""
Download pretrained models (EVA-X and Llama)
"""
import os
import argparse
import requests
from tqdm import tqdm
from huggingface_hub import snapshot_download, login

def download_file(url, output_path):
    """Download file with progress bar"""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'wb') as f, tqdm(
        desc=os.path.basename(output_path),
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for data in response.iter_content(chunk_size=1024):
            size = f.write(data)
            pbar.update(size)

def download_eva_x(model_size='small', output_dir='./models/eva-x'):
    """
    Download EVA-X pretrained weights
    
    Args:
        model_size: 'small' or 'base'
        output_dir: Directory to save weights
    """
    print("\n" + "="*60)
    print(f"Downloading EVA-X-{model_size.capitalize()} Model")
    print("="*60 + "\n")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # EVA-X model URLs
    urls = {
        'small': 'https://hustvl.obs.cn-east-3.myhuaweicloud.com/eva-x/eva_x_small_patch16.pth',
        'base': 'https://hustvl.obs.cn-east-3.myhuaweicloud.com/eva-x/eva_x_base_patch16.pth',
        'tiny': 'https://hustvl.obs.cn-east-3.myhuaweicloud.com/eva-x/eva_x_tiny_patch16.pth'
    }
    
    if model_size not in urls:
        print(f"Error: Invalid model size '{model_size}'")
        print(f"Available options: {list(urls.keys())}")
        return False
    
    url = urls[model_size]
    filename = f"eva_x_{model_size}_patch16.pth"
    output_path = os.path.join(output_dir, filename)
    
    if os.path.exists(output_path):
        print(f"✓ {filename} already exists at {output_path}")
        print("  Skipping download. Delete the file to re-download.")
        return True
    
    try:
        print(f"Downloading from: {url}")
        print(f"Saving to: {output_path}")
        download_file(url, output_path)
        print(f"\n✓ Successfully downloaded {filename}")
        return True
    except Exception as e:
        print(f"\n✗ Error downloading EVA-X: {e}")
        return False

def download_llama(model_name='meta-llama/Llama-3.2-3B-Instruct', 
                   token=None,
                   output_dir='./models/llama'):
    """
    Download Llama model from Hugging Face
    
    Args:
        model_name: Hugging Face model name
        token: Hugging Face access token (required for Llama models)
        output_dir: Directory to save model
    """
    print("\n" + "="*60)
    print(f"Downloading {model_name}")
    print("="*60 + "\n")
    
    if token is None:
        print("Error: Hugging Face token is required to download Llama models")
        print("\nTo get a token:")
        print("1. Go to https://huggingface.co/settings/tokens")
        print("2. Create a new token with 'read' access")
        print("3. Accept the Llama license at https://huggingface.co/meta-llama")
        print("\nThen run:")
        print(f"  python {__file__} --token YOUR_TOKEN")
        return False
    
    # Login to Hugging Face
    try:
        login(token=token)
        print("✓ Successfully logged in to Hugging Face")
    except Exception as e:
        print(f"✗ Login failed: {e}")
        return False
    
    # Download model
    model_output_dir = os.path.join(output_dir, model_name.split('/')[-1])
    
    if os.path.exists(model_output_dir) and os.listdir(model_output_dir):
        print(f"✓ Model already exists at {model_output_dir}")
        print("  Skipping download. Delete the directory to re-download.")
        return True
    
    try:
        print(f"Downloading to: {model_output_dir}")
        print("This may take a while...")
        
        snapshot_download(
            repo_id=model_name,
            local_dir=model_output_dir,
            local_dir_use_symlinks=False,
            token=token
        )
        
        print(f"\n✓ Successfully downloaded {model_name}")
        print(f"  Saved to: {model_output_dir}")
        return True
    except Exception as e:
        print(f"\n✗ Error downloading Llama: {e}")
        print("\nCommon issues:")
        print("- Make sure you've accepted the Llama license")
        print("- Verify your token has 'read' permissions")
        print("- Check your internet connection")
        return False

def check_disk_space(required_gb=50):
    """Check if sufficient disk space is available"""
    import shutil
    
    total, used, free = shutil.disk_usage(".")
    free_gb = free // (2**30)
    
    print("\nDisk Space Check:")
    print(f"  Free: {free_gb:.1f} GB")
    print(f"  Required: ~{required_gb} GB")
    
    if free_gb < required_gb:
        print(f"\n⚠ Warning: Low disk space!")
        print(f"  You may need at least {required_gb}GB for models and data")
        return False
    else:
        print("  ✓ Sufficient disk space available")
        return True

def main():
    parser = argparse.ArgumentParser(description="Download pretrained models")
    parser.add_argument(
        '--eva_size',
        type=str,
        choices=['tiny', 'small', 'base'],
        default='small',
        help='EVA-X model size to download'
    )
    parser.add_argument(
        '--llama_model',
        type=str,
        default='meta-llama/Llama-3.2-3B-Instruct',
        choices=[
            'meta-llama/Llama-3.2-1B-Instruct',
            'meta-llama/Llama-3.2-3B-Instruct'
        ],
        help='Llama model to download'
    )
    parser.add_argument(
        '--token',
        type=str,
        default=None,
        help='Hugging Face access token'
    )
    parser.add_argument(
        '--skip_eva',
        action='store_true',
        help='Skip EVA-X download'
    )
    parser.add_argument(
        '--skip_llama',
        action='store_true',
        help='Skip Llama download'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./models',
        help='Base output directory for models'
    )
    
    args = parser.parse_args()
    
    # Check disk space
    check_disk_space()
    
    success = True
    
    # Download EVA-X
    if not args.skip_eva:
        eva_output_dir = os.path.join(args.output_dir, 'eva-x')
        eva_success = download_eva_x(
            model_size=args.eva_size,
            output_dir=eva_output_dir
        )
        success = success and eva_success
    else:
        print("\nSkipping EVA-X download (--skip_eva)")
    
    # Download Llama
    if not args.skip_llama:
        llama_output_dir = os.path.join(args.output_dir, 'llama')
        llama_success = download_llama(
            model_name=args.llama_model,
            token=args.token,
            output_dir=llama_output_dir
        )
        success = success and llama_success
    else:
        print("\nSkipping Llama download (--skip_llama)")
    
    # Summary
    print("\n" + "="*60)
    if success:
        print("✓ All downloads completed successfully!")
    else:
        print("⚠ Some downloads failed. Please check the errors above.")
    print("="*60 + "\n")
    
    # Next steps
    if success:
        print("Next steps:")
        print("1. Prepare your dataset: python scripts/prepare_data.py")
        print("2. Start training: python train.py")
        print("\nFor more information, see README.md")

if __name__ == "__main__":
    main()

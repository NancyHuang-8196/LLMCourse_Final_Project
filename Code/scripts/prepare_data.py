"""
Download and prepare MIMIC-CXR dataset
"""
import os
import pandas as pd
import argparse
from sklearn.model_selection import train_test_split
from tqdm import tqdm

def download_from_kaggle(dataset_name="simhadrisadaram/cxr-data", output_dir="./data"):
    """Download dataset from Kaggle"""
    try:
        import kaggle
        print(f"Downloading {dataset_name} from Kaggle...")
        kaggle.api.dataset_download_files(
            dataset_name,
            path=output_dir,
            unzip=True
        )
        print(f"✓ Dataset downloaded to {output_dir}")
    except Exception as e:
        print(f"Error downloading from Kaggle: {e}")
        print("\nPlease download manually from:")
        print(f"https://www.kaggle.com/datasets/{dataset_name}")
        return False
    return True

def prepare_mimic_dataset(
    input_csv_path,
    output_dir="./data",
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    random_state=42
):
    """
    Prepare MIMIC-CXR dataset by splitting into train/val/test
    
    Args:
        input_csv_path: Path to the raw CSV file
        output_dir: Directory to save processed files
        train_ratio: Proportion of training data
        val_ratio: Proportion of validation data
        test_ratio: Proportion of test data
        random_state: Random seed for reproducibility
    """
    print("\n" + "="*60)
    print("Preparing MIMIC-CXR Dataset")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    print(f"\nLoading data from {input_csv_path}...")
    df = pd.read_csv(input_csv_path)
    print(f"Total samples: {len(df)}")
    
    # Data cleaning
    print("\nCleaning data...")
    initial_count = len(df)
    
    # Remove rows with missing PA images or text
    df = df.dropna(subset=['PA', 'text'])
    print(f"Removed {initial_count - len(df)} rows with missing PA/text")
    
    # Remove duplicates
    df = df.drop_duplicates(subset=['PA'])
    print(f"After removing duplicates: {len(df)} samples")
    
    # Filter out empty or very short reports
    df['text_length'] = df['text'].str.len()
    df = df[df['text_length'] > 50]  # At least 50 characters
    print(f"After filtering short reports: {len(df)} samples")
    
    # Data statistics
    print("\n" + "-"*60)
    print("Dataset Statistics:")
    print("-"*60)
    print(f"Mean report length: {df['text_length'].mean():.0f} characters")
    print(f"Median report length: {df['text_length'].median():.0f} characters")
    print(f"Min report length: {df['text_length'].min():.0f} characters")
    print(f"Max report length: {df['text_length'].max():.0f} characters")
    
    # Split data
    print(f"\nSplitting data (train={train_ratio}, val={val_ratio}, test={test_ratio})...")
    
    # First split: train and temp (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        random_state=random_state,
        stratify=None  # Can add stratification if needed
    )
    
    # Second split: val and test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio / (val_ratio + test_ratio),
        random_state=random_state
    )
    
    print(f"\nSplit results:")
    print(f"  Training set:   {len(train_df):>6} samples ({len(train_df)/len(df)*100:.1f}%)")
    print(f"  Validation set: {len(val_df):>6} samples ({len(val_df)/len(df)*100:.1f}%)")
    print(f"  Test set:       {len(test_df):>6} samples ({len(test_df)/len(df)*100:.1f}%)")
    
    # Save splits
    train_path = os.path.join(output_dir, 'mimic_train.csv')
    val_path = os.path.join(output_dir, 'mimic_val.csv')
    test_path = os.path.join(output_dir, 'mimic_test.csv')
    
    print(f"\nSaving splits...")
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"✓ Saved to:")
    print(f"  - {train_path}")
    print(f"  - {val_path}")
    print(f"  - {test_path}")
    
    # Save data info
    info = {
        'total_samples': len(df),
        'train_samples': len(train_df),
        'val_samples': len(val_df),
        'test_samples': len(test_df),
        'mean_report_length': float(df['text_length'].mean()),
        'median_report_length': float(df['text_length'].median()),
        'split_ratios': {
            'train': train_ratio,
            'val': val_ratio,
            'test': test_ratio
        }
    }
    
    import json
    info_path = os.path.join(output_dir, 'dataset_info.json')
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)
    print(f"\n✓ Dataset info saved to {info_path}")
    
    print("\n" + "="*60)
    print("Dataset preparation completed!")
    print("="*60)
    
    return train_df, val_df, test_df

def verify_image_paths(csv_path, image_root_dir):
    """Verify that image files exist"""
    print(f"\nVerifying image paths in {csv_path}...")
    df = pd.read_csv(csv_path)
    
    missing_images = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Checking images"):
        if pd.notna(row['PA']):
            image_path = os.path.join(image_root_dir, row['PA'])
            if not os.path.exists(image_path):
                missing_images.append(row['PA'])
    
    if missing_images:
        print(f"⚠ Warning: {len(missing_images)} images not found:")
        for img in missing_images[:10]:  # Show first 10
            print(f"  - {img}")
        if len(missing_images) > 10:
            print(f"  ... and {len(missing_images) - 10} more")
    else:
        print("✓ All images found!")
    
    return len(missing_images) == 0

def main():
    parser = argparse.ArgumentParser(description="Prepare MIMIC-CXR dataset")
    parser.add_argument(
        '--input_csv',
        type=str,
        default='./data/mimic_cxr_data.csv',
        help='Path to raw CSV file'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./data',
        help='Output directory for processed files'
    )
    parser.add_argument(
        '--image_root_dir',
        type=str,
        default='./data/mimic_images',
        help='Root directory containing images'
    )
    parser.add_argument(
        '--download_kaggle',
        action='store_true',
        help='Download dataset from Kaggle'
    )
    parser.add_argument(
        '--verify_images',
        action='store_true',
        help='Verify that all image files exist'
    )
    parser.add_argument(
        '--train_ratio',
        type=float,
        default=0.7,
        help='Proportion of training data'
    )
    parser.add_argument(
        '--val_ratio',
        type=float,
        default=0.15,
        help='Proportion of validation data'
    )
    parser.add_argument(
        '--test_ratio',
        type=float,
        default=0.15,
        help='Proportion of test data'
    )
    
    args = parser.parse_args()
    
    # Download from Kaggle if requested
    if args.download_kaggle:
        success = download_from_kaggle(output_dir=args.output_dir)
        if not success:
            return
    
    # Prepare dataset
    if os.path.exists(args.input_csv):
        train_df, val_df, test_df = prepare_mimic_dataset(
            input_csv_path=args.input_csv,
            output_dir=args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio
        )
        
        # Verify images if requested
        if args.verify_images:
            for split, csv_name in [
                ('train', 'mimic_train.csv'),
                ('val', 'mimic_val.csv'),
                ('test', 'mimic_test.csv')
            ]:
                csv_path = os.path.join(args.output_dir, csv_name)
                verify_image_paths(csv_path, args.image_root_dir)
    else:
        print(f"Error: Input CSV not found at {args.input_csv}")
        print("Please download the dataset first or use --download_kaggle")

if __name__ == "__main__":
    main()

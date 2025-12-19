"""
Check Kaggle dataset structure
"""
import pandas as pd
import os
from pathlib import Path

def check_data_structure(base_path="./data"):
    """Check data structure"""
    
    print("="*60)
    print("Checking Data Structure")
    print("="*60)
    
    # 1. Check CSV files
    print("\n1. Checking CSV files...")
    csv_files = []
    for file in os.listdir(base_path):
        if file.endswith('.csv'):
            csv_files.append(file)
    
    if not csv_files:
        print("  No CSV files found!")
        return
    
    print(f"  Found {len(csv_files)} CSV files:")
    for csv_file in csv_files:
        print(f"    - {csv_file}")
    
    # 2. Check each CSV file
    for csv_file in csv_files:
        csv_path = os.path.join(base_path, csv_file)
        print(f"\n  Analyzing: {csv_file}")
        print("  " + "-"*50)
        
        try:
            df = pd.read_csv(csv_path)
            print(f"    Rows: {len(df)}")
            print(f"    Columns: {list(df.columns)}")
            
            # Check image path columns
            path_cols = ['PA', 'AP', 'Lateral', 'image']
            print(f"\n    Image path examples:")
            for col in path_cols:
                if col in df.columns:
                    sample_val = df[col].dropna().head(1)
                    if not sample_val.empty:
                        print(f"      {col}: {sample_val.iloc[0]}")
            
        except Exception as e:
            print(f"    Error reading CSV: {e}")
    
    # 3. Check image directory
    print("\n2. Checking image directory...")
    image_root = os.path.join(base_path, "official_data_iccv_final", "files")
    
    if os.path.exists(image_root):
        print(f"  Image root exists: {image_root}")
        
        # Check p10-p19 directories
        p_dirs = [f"p{i}" for i in range(10, 20)]
        total_patients = 0
        for p_dir in p_dirs:
            p_path = os.path.join(image_root, p_dir)
            if os.path.exists(p_path):
                subdirs = [d for d in os.listdir(p_path) 
                          if os.path.isdir(os.path.join(p_path, d))]
                total_patients += len(subdirs)
                print(f"    {p_dir}: {len(subdirs)} patient folders")
        
        print(f"\n  Total patient folders: {total_patients}")
        
        # Check a sample image path
        print("\n3. Checking sample image path...")
        sample_path = os.path.join(image_root, "p10", "p10000032", "s50414267")
        if os.path.exists(sample_path):
            print(f"  Sample path exists: p10/p10000032/s50414267")
            files = os.listdir(sample_path)
            print(f"    Files: {len(files)}")
            if files:
                print(f"    Example: {files[0]}")
        else:
            print(f"  Sample path does not exist")
            # Try to find any existing path
            p10_path = os.path.join(image_root, "p10")
            if os.path.exists(p10_path):
                patients = os.listdir(p10_path)
                if patients:
                    first_patient = patients[0]
                    patient_path = os.path.join(p10_path, first_patient)
                    if os.path.isdir(patient_path):
                        studies = os.listdir(patient_path)
                        if studies:
                            print(f"  Found example: p10/{first_patient}/{studies[0]}")
    else:
        print(f"  Image root does NOT exist: {image_root}")
        print("  Please check your directory structure!")
    
    # 4. Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"CSV files: {len(csv_files)}")
    print(f"Files: {', '.join(csv_files)}")
    
    if os.path.exists(image_root):
        print(f"Image directory: OK")
    else:
        print(f"Image directory: NOT FOUND")
    
    # 5. Recommendations
    print("\n" + "="*60)
    print("Next Steps")
    print("="*60)
    
    if 'mimic_cxr_aug_test.csv' not in csv_files:
        print("! No test.csv found")
        print("  -> Run: python split_test_set.py")
    
    print("\n  After fixing issues:")
    print("  1. Update config.yaml with correct paths")
    print("  2. Run: python test_data_loading.py")
    print("="*60)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        base_path = sys.argv[1]
    else:
        base_path = "./data"
    
    check_data_structure(base_path)
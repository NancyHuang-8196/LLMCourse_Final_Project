"""
Evaluate model and save results
"""
import os
import json
import argparse
import yaml
import torch
from datetime import datetime
from tqdm import tqdm
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from models.medical_report_model import MedicalReportGenerator
from data.dataset import create_dataloaders


def evaluate_and_save(checkpoint_path, config_path, output_dir='./evaluation_results'):
    """Evaluate model on test set and save results"""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load config
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print("="*60)
    print("Model Evaluation")
    print("="*60)
    
    # Load model
    print(f"\nLoading model from {checkpoint_path}...")
    model = MedicalReportGenerator(
        eva_model_name=config['model']['eva']['model_name'],
        eva_pretrained_path=config['model']['eva']['pretrained_path'],
        llm_model_path=config['model']['llm']['model_name'],
        use_lora=config['model']['llm']['use_lora']
    )
    
    checkpoint = torch.load(checkpoint_path, map_location='cuda')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model.cuda()
    
    print(f"✓ Model loaded (epoch {checkpoint.get('epoch', 'N/A')})")
    print(f"  Best val loss: {checkpoint.get('best_val_loss', 'N/A')}")
    
    # Load test dataset
    print("\nLoading test dataset...")
    _, _, test_loader = create_dataloaders(
        train_csv=config['data']['train_csv'],
        val_csv=config['data']['val_csv'],
        test_csv=config['data']['test_csv'],
        image_root_dir=config['data']['image_root_dir'],
        tokenizer=model.tokenizer,
        batch_size=config['evaluation']['batch_size'],
        num_workers=config['hardware']['num_workers']
    )
    
    print(f"✓ Test dataset loaded: {len(test_loader.dataset)} samples")
    
    # Initialize metrics
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    smoothie = SmoothingFunction().method4
    
    all_rouge1 = []
    all_rouge2 = []
    all_rougeL = []
    all_bleu = []
    
    sample_results = []
    
    print("\nEvaluating...")
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Evaluating")):
            images = batch['image'].cuda()
            references = batch['raw_text']
            
            for i in range(len(images)):
                # Generate report
                image = images[i]
                reference = references[i]
                
                try:
                    generated = model.generate_report(
                        image,
                        prompt="Generate a detailed medical report for this chest X-ray:"
                    )
                    
                    # Calculate metrics
                    scores = scorer.score(reference, generated)
                    all_rouge1.append(scores['rouge1'].fmeasure)
                    all_rouge2.append(scores['rouge2'].fmeasure)
                    all_rougeL.append(scores['rougeL'].fmeasure)
                    
                    # BLEU
                    import nltk
                    try:
                        ref_tokens = nltk.word_tokenize(reference.lower())
                        gen_tokens = nltk.word_tokenize(generated.lower())
                        bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smoothie)
                        all_bleu.append(bleu)
                    except:
                        all_bleu.append(0.0)
                    
                    # Save first 10 samples for inspection
                    if len(sample_results) < 10:
                        sample_results.append({
                            'sample_id': len(sample_results) + 1,
                            'reference': reference,
                            'generated': generated,
                            'rouge1': scores['rouge1'].fmeasure,
                            'rouge2': scores['rouge2'].fmeasure,
                            'rougeL': scores['rougeL'].fmeasure,
                            'bleu': all_bleu[-1]
                        })
                
                except Exception as e:
                    print(f"\nError generating report: {e}")
                    continue
    
    # Calculate average metrics
    results = {
        'timestamp': datetime.now().isoformat(),
        'checkpoint': checkpoint_path,
        'epoch': checkpoint.get('epoch', 'N/A'),
        'best_val_loss': float(checkpoint.get('best_val_loss', 0)),
        'num_samples': len(all_rouge1),
        'metrics': {
            'rouge1': {
                'mean': float(sum(all_rouge1) / len(all_rouge1)),
                'std': float(torch.tensor(all_rouge1).std().item()),
                'min': float(min(all_rouge1)),
                'max': float(max(all_rouge1))
            },
            'rouge2': {
                'mean': float(sum(all_rouge2) / len(all_rouge2)),
                'std': float(torch.tensor(all_rouge2).std().item()),
                'min': float(min(all_rouge2)),
                'max': float(max(all_rouge2))
            },
            'rougeL': {
                'mean': float(sum(all_rougeL) / len(all_rougeL)),
                'std': float(torch.tensor(all_rougeL).std().item()),
                'min': float(min(all_rougeL)),
                'max': float(max(all_rougeL))
            },
            'bleu': {
                'mean': float(sum(all_bleu) / len(all_bleu)),
                'std': float(torch.tensor(all_bleu).std().item()),
                'min': float(min(all_bleu)),
                'max': float(max(all_bleu))
            }
        },
        'sample_outputs': sample_results
    }
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 1. Save JSON (detailed)
    json_path = os.path.join(output_dir, f'evaluation_results_{timestamp}.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    # 2. Save TXT (summary)
    txt_path = os.path.join(output_dir, f'evaluation_summary_{timestamp}.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("Test Set Evaluation Results\n")
        f.write("="*60 + "\n")
        f.write(f"Timestamp: {results['timestamp']}\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Epoch: {results['epoch']}\n")
        f.write(f"Best Val Loss: {results['best_val_loss']:.4f}\n")
        f.write(f"Test Samples: {results['num_samples']}\n")
        f.write("\n" + "="*60 + "\n")
        f.write("Metrics (Mean ± Std)\n")
        f.write("="*60 + "\n")
        for metric_name, metric_data in results['metrics'].items():
            f.write(f"{metric_name.upper():10s}: {metric_data['mean']:.4f} ± {metric_data['std']:.4f}\n")
            f.write(f"            Range: [{metric_data['min']:.4f}, {metric_data['max']:.4f}]\n")
        f.write("="*60 + "\n")
        
        # Add sample outputs
        f.write("\nSample Outputs (First 10):\n")
        f.write("="*60 + "\n")
        for sample in sample_results:
            f.write(f"\nSample {sample['sample_id']}:\n")
            f.write(f"ROUGE-1: {sample['rouge1']:.4f} | ROUGE-2: {sample['rouge2']:.4f} | BLEU: {sample['bleu']:.4f}\n")
            f.write(f"\nReference:\n{sample['reference'][:200]}...\n")
            f.write(f"\nGenerated:\n{sample['generated'][:200]}...\n")
            f.write("-"*60 + "\n")
    
    # Print results
    print("\n" + "="*60)
    print("Test Set Evaluation Results")
    print("="*60)
    print(f"Samples evaluated: {results['num_samples']}")
    print("\nMetrics:")
    for metric_name, metric_data in results['metrics'].items():
        print(f"  {metric_name.upper():10s}: {metric_data['mean']:.4f} ± {metric_data['std']:.4f}")
    print("="*60)
    
    print(f"\n✓ Detailed results saved to:")
    print(f"  JSON: {json_path}")
    print(f"  TXT:  {txt_path}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results')
    args = parser.parse_args()
    
    evaluate_and_save(args.checkpoint, args.config, args.output_dir)
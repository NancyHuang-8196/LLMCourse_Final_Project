"""
Inference script for Medical Report Generation
"""
import os
import yaml
import argparse
import torch
from PIL import Image
from tqdm import tqdm

from models.medical_report_model import MedicalReportGenerator
from data.dataset import create_dataloaders


class ReportGenerator:
    """Medical Report Generator for inference"""
    
    def __init__(self, checkpoint_path, config):
        self.config = config
        
        print("Loading model...")
        
        # Initialize model
        self.model = MedicalReportGenerator(
            eva_model_name=config['model']['eva']['model_name'],
            eva_pretrained_path=config['model']['eva']['pretrained_path'],
            llm_model_path=config['model']['llm']['model_name'],
            use_lora=config['model']['llm']['use_lora']
        )
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cuda')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.model.cuda()
        
        print(f"✓ Model loaded from {checkpoint_path}")
        print(f"  Checkpoint epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  Best val loss: {checkpoint.get('best_val_loss', 'N/A'):.4f}")
    
    def generate_from_path(self, image_path, prompt=None):
        """Generate report from image path"""
        if prompt is None:
            prompt = self.config['inference']['prompt_template']
        
        image = Image.open(image_path).convert('RGB')
        report = self.model.generate_report(image, prompt=prompt)
        
        return report
    
    def generate_batch(self, image_paths, output_dir=None):
        """Generate reports for multiple images"""
        results = []
        
        for img_path in tqdm(image_paths, desc="Generating reports"):
            report = self.generate_from_path(img_path)
            results.append({
                'image_path': img_path,
                'report': report
            })
            
            # Save to file if output_dir specified
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                filename = os.path.splitext(os.path.basename(img_path))[0]
                output_path = os.path.join(output_dir, f"{filename}_report.txt")
                
                with open(output_path, 'w') as f:
                    f.write(report)
        
        return results


def evaluate_on_test_set(generator, test_loader):
    """Evaluate model on test set"""
    from rouge_score import rouge_scorer
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    import nltk
    
    try:
        nltk.download('punkt', quiet=True)
    except:
        pass
    
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    smoothie = SmoothingFunction().method4
    
    all_rouge1, all_rouge2, all_rougeL, all_bleu = [], [], [], []
    
    print("\nEvaluating on test set...")
    
    for batch in tqdm(test_loader, desc="Evaluating"):
        images = batch['image']
        references = batch['raw_text']
        
        for i in range(len(images)):
            # Generate report
            image = images[i].unsqueeze(0).cuda()
            
            with torch.no_grad():
                # Use model's generate_report method
                generated = generator.model.generate_report(
                    image[0],
                    prompt="Generate a detailed medical report for this chest X-ray:"
                )
            
            reference = references[i]
            
            # Calculate ROUGE scores
            scores = scorer.score(reference, generated)
            all_rouge1.append(scores['rouge1'].fmeasure)
            all_rouge2.append(scores['rouge2'].fmeasure)
            all_rougeL.append(scores['rougeL'].fmeasure)
            
            # Calculate BLEU score
            ref_tokens = nltk.word_tokenize(reference.lower())
            gen_tokens = nltk.word_tokenize(generated.lower())
            bleu = sentence_bleu([ref_tokens], gen_tokens, smoothing_function=smoothie)
            all_bleu.append(bleu)
    
    # Calculate averages
    results = {
        'rouge1': sum(all_rouge1) / len(all_rouge1),
        'rouge2': sum(all_rouge2) / len(all_rouge2),
        'rougeL': sum(all_rougeL) / len(all_rougeL),
        'bleu': sum(all_bleu) / len(all_bleu)
    }
    
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--mode', type=str, default='infer', choices=['infer', 'evaluate'])
    parser.add_argument('--image_path', type=str, help='Single image path for inference')
    parser.add_argument('--image_dir', type=str, help='Directory of images for batch inference')
    parser.add_argument('--output_dir', type=str, default='./outputs')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Initialize generator
    generator = ReportGenerator(args.checkpoint, config)
    
    if args.mode == 'infer':
        if args.image_path:
            # Single image inference
            print(f"\nGenerating report for: {args.image_path}")
            report = generator.generate_from_path(args.image_path)
            
            print("\n" + "="*60)
            print("Generated Report:")
            print("="*60)
            print(report)
            print("="*60 + "\n")
            
            # Save to file
            os.makedirs(args.output_dir, exist_ok=True)
            output_path = os.path.join(args.output_dir, 'generated_report.txt')
            with open(output_path, 'w') as f:
                f.write(report)
            print(f"✓ Report saved to {output_path}")
            
        elif args.image_dir:
            # Batch inference
            image_paths = [
                os.path.join(args.image_dir, f)
                for f in os.listdir(args.image_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            
            print(f"\nFound {len(image_paths)} images")
            results = generator.generate_batch(image_paths, args.output_dir)
            print(f"✓ Reports saved to {args.output_dir}")
            
        else:
            print("Error: Please provide --image_path or --image_dir")
    
    elif args.mode == 'evaluate':
        # Evaluate on test set
        print("\nLoading test dataset...")
        _, _, test_loader = create_dataloaders(
            train_csv=config['data']['train_csv'],
            val_csv=config['data']['val_csv'],
            test_csv=config['data']['test_csv'],
            image_root_dir=config['data']['image_root_dir'],
            tokenizer=generator.model.tokenizer,
            batch_size=config['evaluation']['batch_size'],
            num_workers=config['hardware']['num_workers']
        )
        
        results = evaluate_on_test_set(generator, test_loader)
        
        print("\n" + "="*60)
        print("Test Set Evaluation Results:")
        print("="*60)
        for metric, value in results.items():
            print(f"{metric.upper():10s}: {value:.4f}")
        print("="*60 + "\n")


if __name__ == "__main__":
    main()

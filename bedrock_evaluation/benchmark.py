"""Benchmark multiple AWS Bedrock models on EHRSQL"""

import os
import json
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional

from .model_config import list_available_models, get_model_config, get_model_families


def run_evaluation(
    model_name: str,
    data_file: str,
    schema_file: str,
    output_dir: str,
    db_path: str,
    **kwargs
) -> Dict[str, Any]:
    """Run evaluation for a single model
    
    Args:
        model_name: Model name
        data_file: Dataset file path
        schema_file: Schema file path
        output_dir: Output directory
        db_path: Database file path
        **kwargs: Additional arguments
        
    Returns:
        Evaluation results
    """
    # Create output directory
    model_output_dir = Path(output_dir) / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)
    
    prediction_file = model_output_dir / "predictions.json"
    eval_file = model_output_dir / "evaluation.json"
    
    print(f"\n{'='*80}")
    print(f"Evaluating model: {model_name}")
    print(f"{'='*80}")
    
    # Generate predictions
    from .evaluate_bedrock import evaluate_model
    
    try:
        predictions = evaluate_model(
            model_name=model_name,
            data_file=data_file,
            schema_file=schema_file,
            output_file=str(prediction_file),
            **kwargs
        )
        
        print(f"\n✓ Predictions generated: {len(predictions)}")
        
    except Exception as e:
        print(f"\n✗ Error generating predictions: {str(e)}")
        return {
            'model': model_name,
            'status': 'failed',
            'error': str(e),
            'prediction_file': str(prediction_file)
        }
    
    # Run official evaluation if database exists
    if db_path and os.path.exists(db_path):
        print(f"\nRunning official evaluation...")
        
        try:
            cmd = [
                'python', 'evaluate.py',
                '--data_file', data_file,
                '--pred_file', str(prediction_file),
                '--db_path', db_path,
                '--out_file', str(eval_file)
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600
            )
            
            if result.returncode == 0:
                with open(eval_file, 'r') as f:
                    eval_results = json.load(f)
                
                print(f"\n✓ Evaluation complete")
                print(f"  F1 Answer: {eval_results.get('f1_ans', 0):.2f}")
                print(f"  F1 Execution: {eval_results.get('f1_exec', 0):.2f}")
                
                return {
                    'model': model_name,
                    'status': 'success',
                    'prediction_file': str(prediction_file),
                    'evaluation_file': str(eval_file),
                    'metrics': eval_results
                }
            else:
                print(f"\n✗ Evaluation script failed: {result.stderr}")
                return {
                    'model': model_name,
                    'status': 'eval_failed',
                    'error': result.stderr,
                    'prediction_file': str(prediction_file)
                }
                
        except Exception as e:
            print(f"\n✗ Error running evaluation: {str(e)}")
            return {
                'model': model_name,
                'status': 'eval_error',
                'error': str(e),
                'prediction_file': str(prediction_file)
            }
    else:
        print(f"\nDatabase not found at {db_path}, skipping official evaluation")
        return {
            'model': model_name,
            'status': 'predictions_only',
            'prediction_file': str(prediction_file),
            'note': 'Database not available for evaluation'
        }


def benchmark_models(
    models: List[str],
    data_file: str,
    schema_file: str,
    output_dir: str,
    db_path: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    """Benchmark multiple models
    
    Args:
        models: List of model names
        data_file: Dataset file path
        schema_file: Schema file path
        output_dir: Output directory
        db_path: Database file path (optional)
        **kwargs: Additional arguments
        
    Returns:
        Benchmark results
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(output_dir) / f"benchmark_{timestamp}"
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Benchmark output directory: {output_path}")
    print(f"Models to evaluate: {len(models)}")
    print(f"Dataset: {data_file}")
    
    results = []
    
    for model_name in models:
        result = run_evaluation(
            model_name=model_name,
            data_file=data_file,
            schema_file=schema_file,
            output_dir=str(output_path),
            db_path=db_path,
            **kwargs
        )
        results.append(result)
    
    # Save benchmark summary
    summary = {
        'timestamp': timestamp,
        'dataset': data_file,
        'models_evaluated': len(models),
        'results': results
    }
    
    summary_file = output_path / "benchmark_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"BENCHMARK SUMMARY")
    print(f"{'='*80}")
    print(f"Total models evaluated: {len(models)}")
    print(f"Summary saved to: {summary_file}")
    
    # Print results table
    print(f"\nResults:")
    print(f"{'Model':<30} {'Status':<15} {'F1 Answer':<12} {'F1 Execution':<12}")
    print(f"{'-'*80}")
    
    for result in results:
        model = result['model']
        status = result['status']
        
        if 'metrics' in result:
            f1_ans = result['metrics'].get('f1_ans', 0)
            f1_exec = result['metrics'].get('f1_exec', 0)
            print(f"{model:<30} {status:<15} {f1_ans:<12.2f} {f1_exec:<12.2f}")
        else:
            print(f"{model:<30} {status:<15} {'N/A':<12} {'N/A':<12}")
    
    return summary


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Benchmark multiple AWS Bedrock models on EHRSQL"
    )
    
    parser.add_argument(
        '--models',
        type=str,
        nargs='+',
        help='List of model names to benchmark (space-separated)'
    )
    
    parser.add_argument(
        '--model_family',
        type=str,
        choices=get_model_families(),
        help='Benchmark all models from a specific family'
    )
    
    parser.add_argument(
        '--all_models',
        action='store_true',
        help='Benchmark all available models'
    )
    
    parser.add_argument(
        '--data_file',
        type=str,
        help='Path to dataset JSON file'
    )
    
    parser.add_argument(
        '--schema_file',
        type=str,
        default='dataset/ehrsql/tables.json',
        help='Path to schema file'
    )
    
    parser.add_argument(
        '--db_path',
        type=str,
        default=None,
        help='Path to database file for evaluation'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs/bedrock_benchmark',
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--db_id',
        type=str,
        default='mimic_iii',
        help='Database ID'
    )
    
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Limit number of questions per model'
    )
    
    parser.add_argument(
        '--region',
        type=str,
        default='us-east-1',
        help='AWS region'
    )
    
    parser.add_argument(
        '--list_models',
        action='store_true',
        help='List available models and exit'
    )
    
    return parser.parse_args()


def main():
    """Main entry point"""
    args = parse_args()
    
    if args.list_models:
        print("Available models:")
        for model_name in list_available_models():
            config = get_model_config(model_name)
            print(f"  {model_name:30s} - {config.display_name} ({config.family.value})")
        return
    
    # Check required arguments
    if not args.data_file:
        print("Error: --data_file is required")
        return
    
    # Determine which models to benchmark
    if args.all_models:
        models = list_available_models()
    elif args.model_family:
        from .model_config import list_models_by_family, ModelFamily
        family = ModelFamily(args.model_family)
        models = list_models_by_family(family)
    elif args.models:
        models = args.models
    else:
        print("Error: Must specify --models, --model_family, or --all_models")
        return
    
    # Run benchmark
    benchmark_models(
        models=models,
        data_file=args.data_file,
        schema_file=args.schema_file,
        output_dir=args.output_dir,
        db_path=args.db_path,
        db_id=args.db_id,
        limit=args.limit,
        region_name=args.region
    )


if __name__ == '__main__':
    main()

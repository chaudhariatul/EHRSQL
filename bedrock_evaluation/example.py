"""
Example script demonstrating AWS Bedrock evaluation on EHRSQL

This script shows basic usage of the evaluation system:
1. Loading the dataset and schema
2. Initializing a model
3. Generating SQL from natural language
4. Evaluating predictions
"""

import json
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from bedrock_evaluation.model_config import list_available_models, get_model_config
from bedrock_evaluation.sql_generator import SQLGenerator
from bedrock_evaluation.evaluate_bedrock import load_dataset, load_schema


def main():
    """Run example evaluation"""
    
    print("="*80)
    print("AWS Bedrock EHRSQL Evaluation - Example")
    print("="*80)
    
    # 1. List available models
    print("\n1. Available Models:")
    print("-" * 80)
    models = list_available_models()
    for model_name in models[:5]:  # Show first 5
        config = get_model_config(model_name)
        print(f"  • {model_name:30s} - {config.display_name}")
    print(f"  ... and {len(models) - 5} more models")
    
    # 2. Select a model
    MODEL_NAME = "nova-pro"  # Change to any available model
    print(f"\n2. Selected Model: {MODEL_NAME}")
    print("-" * 80)
    config = get_model_config(MODEL_NAME)
    print(f"  Model ID: {config.model_id}")
    print(f"  Family: {config.family.value}")
    print(f"  Max Tokens: {config.max_tokens}")
    
    # 3. Load dataset
    print("\n3. Loading Dataset:")
    print("-" * 80)
    
    data_file = "dataset/ehrsql/mimic_iii/valid.json"
    schema_file = "dataset/ehrsql/tables.json"
    
    if not Path(data_file).exists():
        print(f"  ✗ Dataset not found: {data_file}")
        print("  Please ensure the dataset is available")
        return
    
    data = load_dataset(data_file)
    schema = load_schema(schema_file, "mimic_iii")
    
    print(f"  ✓ Loaded {len(data)} questions")
    print(f"  ✓ Schema: {schema['db_id']} with {len(schema['table_names'])} tables")
    
    # 4. Initialize SQL generator
    print("\n4. Initializing SQL Generator:")
    print("-" * 80)
    
    try:
        generator = SQLGenerator(
            model_name=MODEL_NAME,
            region_name="us-east-1"
        )
        print(f"  ✓ Generator initialized for {MODEL_NAME}")
    except Exception as e:
        print(f"  ✗ Error initializing generator: {str(e)}")
        print("  Make sure AWS credentials are configured:")
        print("    aws configure")
        print("  Or set environment variables:")
        print("    export AWS_ACCESS_KEY_ID=your_key")
        print("    export AWS_SECRET_ACCESS_KEY=your_secret")
        return
    
    # 5. Generate SQL for sample questions
    print("\n5. Generating SQL Queries:")
    print("-" * 80)
    
    NUM_SAMPLES = 3
    results = []
    
    for idx, item in enumerate(data[:NUM_SAMPLES]):
        question = item['question']
        ground_truth = item.get('query', 'N/A')
        
        print(f"\n[Question {idx+1}/{NUM_SAMPLES}]")
        print(f"Q: {question}")
        
        try:
            predicted_sql = generator.generate_sql(
                question=question,
                schema=schema,
                include_examples=True,
                temperature=0.0
            )
            
            print(f"\nGround Truth SQL:")
            print(f"  {ground_truth[:100]}...")
            print(f"\nPredicted SQL:")
            print(f"  {predicted_sql[:100]}...")
            
            results.append({
                'question': question,
                'ground_truth': ground_truth,
                'predicted': predicted_sql,
                'status': 'success'
            })
            
        except Exception as e:
            print(f"✗ Error: {str(e)}")
            results.append({
                'question': question,
                'ground_truth': ground_truth,
                'predicted': 'null',
                'status': 'error',
                'error': str(e)
            })
    
    # 6. Summary
    print("\n" + "="*80)
    print("Summary:")
    print("="*80)
    successful = sum(1 for r in results if r['status'] == 'success')
    print(f"  Total Questions: {len(results)}")
    print(f"  Successful: {successful}")
    print(f"  Failed: {len(results) - successful}")
    
    # 7. Next steps
    print("\n" + "="*80)
    print("Next Steps:")
    print("="*80)
    print("""
  1. Run evaluation on full dataset:
     python -m bedrock_evaluation.evaluate_bedrock \\
         --model nova-pro \\
         --data_file dataset/ehrsql/mimic_iii/valid.json \\
         --output_file outputs/predictions.json
  
  2. Compare multiple models:
     python -m bedrock_evaluation.benchmark \\
         --models nova-pro claude-3-5-sonnet mistral-large-2 \\
         --data_file dataset/ehrsql/mimic_iii/valid.json \\
         --output_dir outputs/benchmark
  
  3. Use Jupyter notebook for interactive exploration:
     jupyter notebook bedrock_benchmark.ipynb
  
  4. For full evaluation with database:
     # First generate predictions
     python -m bedrock_evaluation.evaluate_bedrock \\
         --model claude-3-5-sonnet \\
         --data_file dataset/ehrsql/mimic_iii/valid.json \\
         --output_file outputs/predictions.json
     
     # Then evaluate with database
     python evaluate.py \\
         --data_file dataset/ehrsql/mimic_iii/valid.json \\
         --pred_file outputs/predictions.json \\
         --db_path dataset/ehrsql/mimic_iii/mimic_iii.sqlite
    """)
    
    print("="*80)


if __name__ == '__main__':
    main()

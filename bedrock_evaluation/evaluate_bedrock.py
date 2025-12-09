"""Evaluate EHRSQL dataset using AWS Bedrock models"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional

from .model_config import list_available_models, get_model_config
from .sql_generator import SQLGenerator


def load_dataset(data_file: str) -> List[Dict[str, Any]]:
    """Load EHRSQL dataset
    
    Args:
        data_file: Path to dataset JSON file
        
    Returns:
        List of data instances
    """
    with open(data_file, 'r') as f:
        data = json.load(f)
    return data


def load_schema(schema_file: str, db_id: str) -> Dict[str, Any]:
    """Load database schema
    
    Args:
        schema_file: Path to tables.json
        db_id: Database ID (e.g., 'mimic_iii', 'eicu')
        
    Returns:
        Schema dictionary for the specified database
    """
    with open(schema_file, 'r') as f:
        schemas = json.load(f)
    
    for schema in schemas:
        if schema['db_id'] == db_id:
            return schema
    
    raise ValueError(f"Schema for database '{db_id}' not found in {schema_file}")


def evaluate_model(
    model_name: str,
    data_file: str,
    schema_file: str,
    output_file: str,
    db_id: str = "mimic_iii",
    limit: Optional[int] = None,
    include_examples: bool = True,
    region_name: str = "us-east-1",
    use_converse: bool = True,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> Dict[str, str]:
    """Evaluate a Bedrock model on EHRSQL dataset
    
    Args:
        model_name: Name of the model from registry
        data_file: Path to dataset JSON file
        schema_file: Path to tables.json
        output_file: Path to save predictions
        db_id: Database ID
        limit: Maximum number of questions to evaluate (None for all)
        include_examples: Whether to include few-shot examples in prompt
        region_name: AWS region
        use_converse: Whether to use Converse API
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        
    Returns:
        Dictionary of predictions
    """
    print(f"Loading model: {model_name}")
    model_config = get_model_config(model_name)
    print(f"Model ID: {model_config.model_id}")
    print(f"Model Family: {model_config.family.value}")
    print(f"Model Type: {model_config.model_type.value}")
    
    # Load dataset and schema
    print(f"\nLoading dataset from {data_file}")
    data = load_dataset(data_file)
    
    print(f"Loading schema from {schema_file}")
    schema = load_schema(schema_file, db_id)
    
    # Limit dataset if specified
    if limit:
        data = data[:limit]
        print(f"Limited to {limit} questions")
    
    print(f"\nTotal questions to evaluate: {len(data)}")
    
    # Create SQL generator
    generator = SQLGenerator(
        model_name=model_name,
        region_name=region_name,
        use_converse=use_converse
    )
    
    # Generate predictions
    print("\nGenerating SQL queries...")
    predictions = {}
    
    for idx, item in enumerate(data):
        question_id = item['id']
        question_text = item['question']
        
        if (idx + 1) % 10 == 0:
            print(f"Progress: {idx + 1}/{len(data)}")
        
        try:
            sql = generator.generate_sql(
                question=question_text,
                schema=schema,
                include_examples=include_examples,
                temperature=temperature,
                maxTokens=max_tokens
            )
            predictions[question_id] = sql
        except Exception as e:
            print(f"Error on question {question_id}: {str(e)}")
            predictions[question_id] = 'null'
    
    # Save predictions
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(predictions, f, indent=2)
    
    print(f"\nPredictions saved to {output_file}")
    print(f"Total predictions: {len(predictions)}")
    
    return predictions


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Evaluate EHRSQL dataset using AWS Bedrock models"
    )
    
    parser.add_argument(
        '--model',
        type=str,
        help='Model name from registry (e.g., nova-pro, claude-3-5-sonnet)'
    )
    
    parser.add_argument(
        '--data_file',
        type=str,
        help='Path to dataset JSON file (e.g., dataset/ehrsql/mimic_iii/valid.json)'
    )
    
    parser.add_argument(
        '--schema_file',
        type=str,
        default='dataset/ehrsql/tables.json',
        help='Path to schema file (tables.json)'
    )
    
    parser.add_argument(
        '--output_file',
        type=str,
        help='Path to save predictions JSON file'
    )
    
    parser.add_argument(
        '--db_id',
        type=str,
        default='mimic_iii',
        choices=['mimic_iii', 'eicu'],
        help='Database ID'
    )
    
    parser.add_argument(
        '--limit',
        type=int,
        default=None,
        help='Limit number of questions to evaluate'
    )
    
    parser.add_argument(
        '--no_examples',
        action='store_true',
        help='Disable few-shot examples in prompt'
    )
    
    parser.add_argument(
        '--region',
        type=str,
        default='us-east-1',
        help='AWS region name'
    )
    
    parser.add_argument(
        '--no_converse',
        action='store_true',
        help='Use legacy InvokeModel API instead of Converse API'
    )
    
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.0,
        help='Sampling temperature'
    )
    
    parser.add_argument(
        '--max_tokens',
        type=int,
        default=4096,
        help='Maximum tokens to generate'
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
    if not args.model:
        print("Error: --model is required")
        return
    if not args.data_file:
        print("Error: --data_file is required")
        return
    if not args.output_file:
        print("Error: --output_file is required")
        return
    
    evaluate_model(
        model_name=args.model,
        data_file=args.data_file,
        schema_file=args.schema_file,
        output_file=args.output_file,
        db_id=args.db_id,
        limit=args.limit,
        include_examples=not args.no_examples,
        region_name=args.region,
        use_converse=not args.no_converse,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )


if __name__ == '__main__':
    main()

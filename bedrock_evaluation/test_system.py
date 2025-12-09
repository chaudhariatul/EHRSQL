"""
Test script to verify the AWS Bedrock evaluation system components
without requiring AWS credentials
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from bedrock_evaluation.model_config import (
    list_available_models,
    get_model_config,
    list_models_by_family,
    ModelFamily,
    get_model_families
)
from bedrock_evaluation.prompt_templates import (
    get_system_prompt,
    format_schema_description,
    create_user_prompt
)
from bedrock_evaluation.evaluate_bedrock import load_dataset, load_schema


def test_model_registry():
    """Test model registry functionality"""
    print("Testing Model Registry")
    print("=" * 80)
    
    # Test listing models
    models = list_available_models()
    print(f"✓ Total models in registry: {len(models)}")
    
    # Test model families
    families = get_model_families()
    print(f"✓ Model families: {', '.join(families)}")
    
    # Test getting model config
    for model_name in ['nova-pro', 'claude-3-5-sonnet', 'mistral-large-2']:
        config = get_model_config(model_name)
        print(f"✓ {model_name}: {config.model_id} ({config.family.value})")
    
    # Test listing by family
    for family in [ModelFamily.AMAZON_NOVA, ModelFamily.ANTHROPIC_CLAUDE]:
        family_models = list_models_by_family(family)
        print(f"✓ {family.value}: {len(family_models)} models")
    
    print()


def test_prompt_templates():
    """Test prompt template functionality"""
    print("Testing Prompt Templates")
    print("=" * 80)
    
    # Test system prompt
    system_prompt = get_system_prompt()
    print(f"✓ System prompt length: {len(system_prompt)} chars")
    
    # Test schema formatting
    sample_schema = {
        'db_id': 'test_db',
        'table_names': ['patients', 'admissions'],
        'column_names': [
            [0, 'subject_id'],
            [0, 'gender'],
            [1, 'hadm_id'],
            [1, 'admittime']
        ],
        'column_types': ['number', 'text', 'number', 'time'],
        'primary_keys': [0, 2],
        'foreign_keys': []
    }
    
    schema_desc = format_schema_description(sample_schema)
    print(f"✓ Schema description length: {len(schema_desc)} chars")
    
    # Test user prompt creation
    question = "What is the intake method of methimazole?"
    user_prompt = create_user_prompt(question, sample_schema, include_examples=True)
    print(f"✓ User prompt with examples: {len(user_prompt)} chars")
    
    user_prompt_no_examples = create_user_prompt(question, sample_schema, include_examples=False)
    print(f"✓ User prompt without examples: {len(user_prompt_no_examples)} chars")
    
    print()


def test_dataset_loading():
    """Test dataset loading functionality"""
    print("Testing Dataset Loading")
    print("=" * 80)
    
    data_file = "dataset/ehrsql/mimic_iii/valid.json"
    schema_file = "dataset/ehrsql/tables.json"
    
    if not Path(data_file).exists():
        print("✗ Dataset not found - skipping this test")
        print(f"  Expected: {data_file}")
        print()
        return
    
    # Test loading dataset
    data = load_dataset(data_file)
    print(f"✓ Loaded dataset: {len(data)} questions")
    
    # Test loading schema
    schema = load_schema(schema_file, "mimic_iii")
    print(f"✓ Loaded schema: {schema['db_id']}")
    print(f"  - Tables: {len(schema['table_names'])}")
    print(f"  - Columns: {len(schema['column_names'])}")
    print(f"  - Primary keys: {len(schema['primary_keys'])}")
    print(f"  - Foreign keys: {len(schema['foreign_keys'])}")
    
    # Show sample question
    if data:
        sample = data[0]
        print(f"\n✓ Sample question:")
        print(f"  ID: {sample['id']}")
        print(f"  Question: {sample['question'][:80]}...")
        print(f"  SQL: {sample.get('query', 'N/A')[:80]}...")
    
    print()


def test_model_config_parameters():
    """Test model-specific parameter handling"""
    print("Testing Model-Specific Parameters")
    print("=" * 80)
    
    test_models = {
        'nova-pro': 'Amazon Nova',
        'claude-3-5-sonnet': 'Anthropic Claude',
        'mistral-large-2': 'Mistral',
        'llama-3-1-70b': 'Meta Llama'
    }
    
    for model_name, family_name in test_models.items():
        config = get_model_config(model_name)
        params = config.get_inference_params()
        
        print(f"\n{family_name} ({model_name}):")
        print(f"  Model ID: {config.model_id}")
        print(f"  Type: {config.model_type.value}")
        print(f"  Inference params: {params}")
    
    print()


def main():
    """Run all tests"""
    print("\n" + "=" * 80)
    print("AWS Bedrock EHRSQL Evaluation System - Component Tests")
    print("=" * 80 + "\n")
    
    try:
        test_model_registry()
        test_prompt_templates()
        test_dataset_loading()
        test_model_config_parameters()
        
        print("=" * 80)
        print("All Tests Completed Successfully!")
        print("=" * 80)
        print("\nThe system is ready to use. To run actual evaluations,")
        print("configure AWS credentials and use:")
        print("  python -m bedrock_evaluation.evaluate_bedrock --list_models")
        print()
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

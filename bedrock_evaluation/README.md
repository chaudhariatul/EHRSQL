# AWS Bedrock Evaluation System for EHRSQL

A comprehensive evaluation system for benchmarking AWS Bedrock models on the EHRSQL (Electronic Health Records SQL) dataset.

## Features

- **Multi-Model Support**: Evaluate any model hosted on AWS Bedrock
  - Amazon Nova (Micro, Lite, Pro)
  - Anthropic Claude (3.5 Sonnet, 3 Opus, 3 Sonnet, 3 Haiku)
  - Mistral (Large 2, Large, Small, Mixtral 8x7B)
  - Meta Llama (3.2 90B, 3.2 11B, 3.1 70B)
  - AI21 Labs Jamba (1.5 Large, 1.5 Mini)
  - Cohere Command (R+, R)

- **Model-Specific Parameter Handling**: Automatically handles different parameter requirements
  - Standard models: temperature, top_p, max_tokens
  - Reasoning models: specialized parameter configurations
  - Family-specific formats: Nova, Claude, Mistral, Llama, etc.

- **Flexible APIs**: Supports both Converse API (recommended) and legacy InvokeModel API

- **Comprehensive Evaluation**: 
  - SQL generation from natural language
  - Execution-based evaluation with official EHRSQL metrics
  - Batch processing for multiple models

## Installation

Install required dependencies:

```bash
pip install -r bedrock_evaluation/requirements.txt
```

Or install manually:

```bash
pip install boto3 botocore pandas func-timeout
```

## Prerequisites

1. **AWS Credentials**: Configure AWS credentials with access to Bedrock:
   ```bash
   aws configure
   # or set environment variables:
   export AWS_ACCESS_KEY_ID=your_key
   export AWS_SECRET_ACCESS_KEY=your_secret
   export AWS_DEFAULT_REGION=us-east-1
   ```

2. **Bedrock Model Access**: Enable model access in AWS Bedrock console for models you want to use

3. **EHRSQL Dataset**: Dataset is included in this repository under `dataset/ehrsql/`

## Quick Start

### 1. List Available Models

```bash
python -m bedrock_evaluation.evaluate_bedrock --list_models
```

### 2. Evaluate a Single Model

```bash
python -m bedrock_evaluation.evaluate_bedrock \
    --model nova-pro \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --schema_file dataset/ehrsql/tables.json \
    --output_file outputs/nova_pro_predictions.json \
    --limit 100
```

### 3. Run Full Evaluation (with database)

```bash
# Step 1: Generate predictions
python -m bedrock_evaluation.evaluate_bedrock \
    --model claude-3-5-sonnet \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --output_file outputs/claude_predictions.json

# Step 2: Evaluate with database
python evaluate.py \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --pred_file outputs/claude_predictions.json \
    --db_path dataset/ehrsql/mimic_iii/mimic_iii.sqlite
```

### 4. Benchmark Multiple Models

```bash
python -m bedrock_evaluation.benchmark \
    --models nova-pro claude-3-5-sonnet mistral-large-2 \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --db_path dataset/ehrsql/mimic_iii/mimic_iii.sqlite \
    --output_dir outputs/benchmark_results
```

## Usage Examples

### Python API

```python
from bedrock_evaluation.sql_generator import SQLGenerator
from bedrock_evaluation.evaluate_bedrock import load_dataset, load_schema

# Initialize generator
generator = SQLGenerator(
    model_name="nova-pro",
    region_name="us-east-1"
)

# Load data
schema = load_schema("dataset/ehrsql/tables.json", "mimic_iii")
data = load_dataset("dataset/ehrsql/mimic_iii/valid.json")

# Generate SQL
question = data[0]['question']
sql = generator.generate_sql(
    question=question,
    schema=schema,
    include_examples=True,
    temperature=0.0
)

print(f"Question: {question}")
print(f"SQL: {sql}")
```

### Jupyter Notebook

Open the included notebook for interactive evaluation:

```bash
jupyter notebook bedrock_benchmark.ipynb
```

The notebook demonstrates:
- Dataset setup and loading
- Single model evaluation
- Multi-model benchmarking
- Parameter customization
- Results visualization

## Command-Line Interface

### evaluate_bedrock.py

Main evaluation script for single models.

**Arguments:**
- `--model`: Model name from registry (required)
- `--data_file`: Path to dataset JSON file (required)
- `--schema_file`: Path to tables.json (default: dataset/ehrsql/tables.json)
- `--output_file`: Path to save predictions (required)
- `--db_id`: Database ID (default: mimic_iii)
- `--limit`: Limit number of questions
- `--no_examples`: Disable few-shot examples
- `--region`: AWS region (default: us-east-1)
- `--no_converse`: Use legacy InvokeModel API
- `--temperature`: Sampling temperature (default: 0.0)
- `--max_tokens`: Maximum tokens (default: 4096)
- `--list_models`: List available models

**Example:**
```bash
python -m bedrock_evaluation.evaluate_bedrock \
    --model mistral-large-2 \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --output_file outputs/mistral_predictions.json \
    --temperature 0.0 \
    --limit 50
```

### benchmark.py

Batch evaluation script for multiple models.

**Arguments:**
- `--models`: Space-separated list of model names
- `--model_family`: Benchmark all models from a family (amazon-nova, anthropic-claude, mistral)
- `--all_models`: Benchmark all available models
- `--data_file`: Path to dataset JSON file (required)
- `--schema_file`: Path to tables.json
- `--db_path`: Path to database file for evaluation
- `--output_dir`: Output directory (default: outputs/bedrock_benchmark)
- `--db_id`: Database ID
- `--limit`: Limit per model
- `--region`: AWS region
- `--list_models`: List available models

**Examples:**
```bash
# Benchmark specific models
python -m bedrock_evaluation.benchmark \
    --models nova-micro nova-lite nova-pro \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --db_path dataset/ehrsql/mimic_iii/mimic_iii.sqlite \
    --output_dir outputs/nova_benchmark

# Benchmark all Nova models
python -m bedrock_evaluation.benchmark \
    --model_family amazon-nova \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --limit 100

# Benchmark all available models
python -m bedrock_evaluation.benchmark \
    --all_models \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --limit 50
```

## Model Registry

The system includes a comprehensive model registry with pre-configured parameters for each model family. Models are organized by:

- **Model Family**: Amazon Nova, Anthropic Claude, Mistral, Meta Llama, AI21 Labs, Cohere
- **Model Type**: Standard or Reasoning
- **Parameters**: Max tokens, temperature, top_p, and family-specific settings

### Supported Models

**Amazon Nova:**
- `nova-micro`: us.amazon.nova-micro-v1:0
- `nova-lite`: us.amazon.nova-lite-v1:0
- `nova-pro`: us.amazon.nova-pro-v1:0

**Anthropic Claude:**
- `claude-3-5-sonnet-v2`: us.anthropic.claude-3-5-sonnet-20241022-v2:0
- `claude-3-5-sonnet`: anthropic.claude-3-5-sonnet-20240620-v1:0
- `claude-3-opus`: anthropic.claude-3-opus-20240229-v1:0
- `claude-3-sonnet`: anthropic.claude-3-sonnet-20240229-v1:0
- `claude-3-haiku`: anthropic.claude-3-haiku-20240307-v1:0

**Mistral:**
- `mistral-large-2`: mistral.mistral-large-2407-v1:0
- `mistral-large`: mistral.mistral-large-2402-v1:0
- `mistral-small`: mistral.mistral-small-2402-v1:0
- `mixtral-8x7b`: mistral.mixtral-8x7b-instruct-v0:1

**Meta Llama:**
- `llama-3-2-90b`: us.meta.llama3-2-90b-instruct-v1:0
- `llama-3-2-11b`: us.meta.llama3-2-11b-instruct-v1:0
- `llama-3-1-70b`: meta.llama3-1-70b-instruct-v1:0

**AI21 Labs:**
- `jamba-1-5-large`: ai21.jamba-1-5-large-v1:0
- `jamba-1-5-mini`: ai21.jamba-1-5-mini-v1:0

**Cohere:**
- `cohere-command-r-plus`: cohere.command-r-plus-v1:0
- `cohere-command-r`: cohere.command-r-v1:0

## Architecture

### Module Structure

```
bedrock_evaluation/
├── __init__.py              # Package initialization
├── model_config.py          # Model registry and configuration
├── bedrock_client.py        # AWS Bedrock API client
├── prompt_templates.py      # Text-to-SQL prompt templates
├── sql_generator.py         # SQL generation logic
├── evaluate_bedrock.py      # Single model evaluation
├── benchmark.py             # Multi-model benchmarking
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

### Key Components

1. **ModelConfig**: Defines model parameters and inference configuration
2. **BedrockClient**: Handles API communication with AWS Bedrock
3. **SQLGenerator**: Generates SQL queries from natural language
4. **Prompt Templates**: Formats prompts for text-to-SQL task

### API Support

The system supports two Bedrock APIs:

1. **Converse API** (Recommended): Modern unified interface
   - Consistent message format
   - Better error handling
   - Automatic fallback to legacy API

2. **InvokeModel API** (Legacy): Direct model invocation
   - Required for some older models
   - Model-specific request/response formats

## Database Setup (Optional)

For full evaluation with SQL execution metrics, you need the EHRSQL databases.

### Obtaining Databases

1. **MIMIC-III**: https://physionet.org/content/mimiciii/1.4/
   - Request credentialed access (free for researchers)
   - Complete required training
   - Download CSV files

2. **eICU**: https://physionet.org/content/eicu-crd/2.0/
   - Similar access process as MIMIC-III

### Preprocessing Databases

After obtaining raw data, preprocess to create SQLite databases:

```bash
cd preprocess

# MIMIC-III
python preprocess_db.py \
    --data_dir /path/to/mimic_iii_csv \
    --db_name mimic_iii \
    --deid \
    --timeshift \
    --current_time "2105-12-31 23:59:00" \
    --start_year 2100 \
    --time_span 5 \
    --cur_patient_ratio 0.1

# eICU
python preprocess_db.py \
    --data_dir /path/to/eicu_csv \
    --db_name eicu \
    --deid \
    --timeshift \
    --current_time "2105-12-31 23:59:00"
```

This creates SQLite database files that can be used with the evaluation script.

## Evaluation Metrics

The EHRSQL evaluation provides two sets of metrics:

### Answerability Metrics
- **Precision (Ans)**: % of predicted answerable queries that are actually answerable
- **Recall (Ans)**: % of actually answerable queries predicted as answerable
- **F1 (Ans)**: Harmonic mean of precision and recall for answerability

### Execution Metrics
- **Precision (Exec)**: % of predicted queries that execute correctly
- **Recall (Exec)**: % of ground truth queries matched by predictions
- **F1 (Exec)**: Harmonic mean of precision and recall for execution

## Advanced Usage

### Custom Model Parameters

Override default parameters for specific use cases:

```python
sql = generator.generate_sql(
    question=question,
    schema=schema,
    temperature=0.7,      # Higher for more variation
    maxTokens=2048,       # Custom token limit
    topP=0.95            # Nucleus sampling
)
```

### Adding New Models

To add a new model to the registry:

```python
# In model_config.py
MODEL_REGISTRY["your-model-name"] = ModelConfig(
    model_id="your.model.id.on.bedrock",
    family=ModelFamily.AMAZON_NOVA,  # Or appropriate family
    model_type=ModelType.STANDARD,
    display_name="Your Model Display Name",
    max_tokens=4096,
    temperature=0.0,
    top_p=0.9,
    additional_params={}
)
```

### Custom Prompt Templates

Modify prompts for different use cases:

```python
from bedrock_evaluation.prompt_templates import get_system_prompt, create_user_prompt

# Customize system prompt
custom_system = get_system_prompt() + "\nAdditional instructions..."

# Generate with custom prompt
response = client.invoke_model(
    model_config=config,
    system_prompt=custom_system,
    user_prompt=user_prompt
)
```

## Troubleshooting

### Common Issues

**1. Access Denied Error**
- Ensure AWS credentials are configured
- Verify Bedrock model access is enabled in AWS Console
- Check IAM permissions for bedrock:InvokeModel

**2. Model Not Found**
- Verify model is available in your region
- Check model ID matches Bedrock documentation
- Use `--list_models` to see available models

**3. Timeout Errors**
- Increase timeout for large datasets
- Consider using `--limit` for testing
- Check network connectivity to AWS

**4. Out of Memory**
- Process data in smaller batches
- Use `--limit` parameter
- Reduce `--max_tokens` if needed

### Debug Mode

Enable verbose logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Performance Tips

1. **Use Converse API**: Generally faster and more reliable
2. **Batch Processing**: Use benchmark script for multiple models
3. **Temperature**: Use 0.0 for deterministic SQL generation
4. **Caching**: Consider caching schema descriptions for repeated queries
5. **Parallel Processing**: Run multiple evaluations in parallel for different models

## Contributing

To extend this system:

1. Add new models to `model_config.py`
2. Update prompt templates in `prompt_templates.py`
3. Extend client methods in `bedrock_client.py` for new model families
4. Add evaluation metrics or visualizations as needed

## Citation

If you use this evaluation system, please cite the EHRSQL paper:

```bibtex
@article{lee2022ehrsql,
  title={EHRSQL: A Practical Text-to-SQL Benchmark for Electronic Health Records},
  author={Lee, Gyubok and Hwang, Hyeonji and Bae, Seongsu and Kwon, Yeonsu and Shin, Woncheol and Yang, Seongjun and Seo, Minjoon and Kim, Jong-Yeup and Choi, Edward},
  journal={Advances in Neural Information Processing Systems},
  volume={35},
  pages={15589--15601},
  year={2022}
}
```

## License

This evaluation system follows the same license as the EHRSQL repository.

## Support

For issues or questions:
- EHRSQL repository: https://github.com/glee4810/EHRSQL
- AWS Bedrock documentation: https://docs.aws.amazon.com/bedrock/
- Open an issue in the repository

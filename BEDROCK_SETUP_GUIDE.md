# AWS Bedrock Evaluation System - Setup Guide

This guide provides step-by-step instructions for setting up and using the AWS Bedrock evaluation system for EHRSQL.

## Quick Start (5 minutes)

### 1. Install Dependencies

```bash
pip install boto3 botocore pandas func-timeout
```

### 2. Configure AWS Credentials

```bash
aws configure
# Enter your AWS Access Key ID
# Enter your AWS Secret Access Key
# Enter default region (e.g., us-east-1)
```

Or set environment variables:
```bash
export AWS_ACCESS_KEY_ID=your_key_here
export AWS_SECRET_ACCESS_KEY=your_secret_here
export AWS_DEFAULT_REGION=us-east-1
```

### 3. Enable Model Access

1. Go to AWS Console → Amazon Bedrock
2. Navigate to "Model access" in the left sidebar
3. Click "Manage model access"
4. Enable access for the models you want to use:
   - Amazon Nova (Micro, Lite, Pro)
   - Anthropic Claude (3.5 Sonnet, 3 Opus, 3 Haiku)
   - Mistral (Large 2, Small)
   - Others as needed

### 4. Run Your First Evaluation

```bash
# List available models
python -m bedrock_evaluation.evaluate_bedrock --list_models

# Evaluate with a small sample
python -m bedrock_evaluation.evaluate_bedrock \
    --model nova-pro \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --output_file outputs/my_first_eval.json \
    --limit 10
```

## Complete Usage Examples

### Single Model Evaluation

```bash
# Evaluate Claude 3.5 Sonnet on validation set
python -m bedrock_evaluation.evaluate_bedrock \
    --model claude-3-5-sonnet \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --schema_file dataset/ehrsql/tables.json \
    --output_file outputs/claude_predictions.json \
    --temperature 0.0 \
    --max_tokens 4096
```

### Multi-Model Benchmark

```bash
# Compare multiple models
python -m bedrock_evaluation.benchmark \
    --models nova-pro claude-3-5-sonnet mistral-large-2 \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --output_dir outputs/benchmark_results \
    --limit 100
```

### Full Evaluation with Database

If you have the MIMIC-III database:

```bash
# Step 1: Generate predictions
python -m bedrock_evaluation.evaluate_bedrock \
    --model nova-pro \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --output_file outputs/nova_predictions.json

# Step 2: Evaluate with database
python evaluate.py \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --pred_file outputs/nova_predictions.json \
    --db_path dataset/ehrsql/mimic_iii/mimic_iii.sqlite
```

### Jupyter Notebook

For interactive exploration:

```bash
jupyter notebook bedrock_benchmark.ipynb
```

## Python API Usage

```python
from bedrock_evaluation.sql_generator import SQLGenerator
from bedrock_evaluation.evaluate_bedrock import load_dataset, load_schema

# Initialize generator
generator = SQLGenerator(model_name="nova-pro", region_name="us-east-1")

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
print(f"Generated SQL: {sql}")
```

## Model Selection Guide

### By Speed
- **Fastest**: Nova Micro, Claude Haiku
- **Medium**: Nova Lite, Mistral Small
- **Slower but better**: Nova Pro, Claude 3.5 Sonnet, Mistral Large 2

### By Accuracy
- **Best**: Claude 3.5 Sonnet, Nova Pro, Mistral Large 2
- **Good**: Claude 3 Opus, Mistral Large
- **Acceptable**: Nova Lite, Claude 3 Haiku

### By Cost
- **Most economical**: Nova Micro, Claude Haiku
- **Balanced**: Nova Lite, Mistral Small
- **Premium**: Claude 3.5 Sonnet, Claude 3 Opus

## Troubleshooting

### "Unable to locate credentials"

**Solution**: Configure AWS credentials
```bash
aws configure
```

### "Access Denied" when calling Bedrock

**Solution**: 
1. Check model access in AWS Console
2. Verify IAM permissions include `bedrock:InvokeModel`

### "Model not found" error

**Solution**: 
1. Verify model is available in your region
2. Check model ID with `--list_models`
3. Some models may require different regions

### Rate limiting or throttling

**Solution**: 
1. Add delays between requests
2. Use `--limit` to process smaller batches
3. Request quota increases in AWS Console

### Out of memory

**Solution**: 
1. Reduce `--max_tokens` parameter
2. Process in smaller batches with `--limit`
3. Use models with smaller context windows

## Advanced Configuration

### Custom Parameters

```bash
# Use higher temperature for more variation
python -m bedrock_evaluation.evaluate_bedrock \
    --model nova-pro \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --output_file outputs/creative.json \
    --temperature 0.7 \
    --max_tokens 2048
```

### Different AWS Regions

```bash
# Use a different region
python -m bedrock_evaluation.evaluate_bedrock \
    --model claude-3-5-sonnet \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --output_file outputs/predictions.json \
    --region us-west-2
```

### Disable Few-Shot Examples

```bash
# Zero-shot evaluation (no examples)
python -m bedrock_evaluation.evaluate_bedrock \
    --model mistral-large-2 \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --output_file outputs/zeroshot.json \
    --no_examples
```

## Database Setup (Optional)

For full evaluation with SQL execution metrics, obtain the databases:

### MIMIC-III Database

1. Request access: https://physionet.org/content/mimiciii/1.4/
2. Complete required training
3. Download CSV files
4. Preprocess:

```bash
cd preprocess
python preprocess_db.py \
    --data_dir /path/to/mimic_csv \
    --db_name mimic_iii \
    --deid \
    --timeshift \
    --current_time "2105-12-31 23:59:00" \
    --start_year 2100 \
    --time_span 5 \
    --cur_patient_ratio 0.1
```

### eICU Database

1. Request access: https://physionet.org/content/eicu-crd/2.0/
2. Follow similar steps as MIMIC-III

## System Architecture

```
bedrock_evaluation/
├── model_config.py          # Model registry and configurations
├── bedrock_client.py        # AWS Bedrock API client
├── prompt_templates.py      # Text-to-SQL prompts
├── sql_generator.py         # SQL generation logic
├── evaluate_bedrock.py      # Single model evaluation
├── benchmark.py             # Multi-model benchmarking
└── example.py              # Usage examples
```

## Performance Tips

1. **Use Converse API**: Default and recommended (fallback to legacy API available)
2. **Batch processing**: Use benchmark script for multiple models
3. **Temperature 0.0**: Best for deterministic SQL generation
4. **Appropriate limits**: Start with `--limit 10` for testing
5. **Region selection**: Choose region with better Bedrock availability

## Getting Help

- **Documentation**: See `bedrock_evaluation/README.md`
- **Test system**: Run `python bedrock_evaluation/test_system.py`
- **Example code**: Run `python bedrock_evaluation/example.py`
- **AWS Bedrock docs**: https://docs.aws.amazon.com/bedrock/
- **EHRSQL paper**: https://arxiv.org/abs/2301.07695

## Next Steps

1. Start with a small evaluation (`--limit 10`)
2. Test multiple models to find the best one
3. Run full evaluations on validation set
4. Obtain database for execution-based metrics
5. Benchmark on test set for final results

## Cost Considerations

- Start with smaller, cheaper models (Nova Micro, Claude Haiku)
- Use `--limit` to control evaluation size
- Monitor AWS Bedrock pricing in your account
- Consider caching results to avoid re-evaluation

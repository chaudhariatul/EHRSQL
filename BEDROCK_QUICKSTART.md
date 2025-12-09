# AWS Bedrock Evaluation - Quick Start Guide

## What Was Created

A complete AWS Bedrock evaluation system for EHRSQL with:

✅ **19+ pre-configured models** from 6 families (Amazon Nova, Anthropic Claude, Mistral, Meta Llama, AI21 Labs, Cohere)
✅ **Automatic parameter handling** for different model types (standard vs reasoning)
✅ **Command-line tools** for single and multi-model evaluation
✅ **Python API** for programmatic access
✅ **Jupyter notebook** for interactive exploration
✅ **Comprehensive documentation** and examples

## 3-Step Quick Start

### 1. Install Dependencies

```bash
pip install boto3 botocore
```

### 2. Configure AWS

```bash
aws configure
# Enter your AWS credentials
```

### 3. Run First Evaluation

```bash
# List available models
python -m bedrock_evaluation.evaluate_bedrock --list_models

# Test with 10 questions
python -m bedrock_evaluation.evaluate_bedrock \
    --model nova-pro \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --output_file outputs/test.json \
    --limit 10
```

## File Structure

```
EHRSQL/
├── bedrock_evaluation/           # Core evaluation system
│   ├── model_config.py          # 19+ models across 6 families
│   ├── bedrock_client.py        # AWS Bedrock API client
│   ├── prompt_templates.py      # Text-to-SQL prompts
│   ├── sql_generator.py         # SQL generation logic
│   ├── evaluate_bedrock.py      # Single model evaluation CLI
│   ├── benchmark.py             # Multi-model benchmark CLI
│   ├── example.py               # Usage examples
│   ├── test_system.py           # Component tests
│   ├── requirements.txt         # Dependencies
│   └── README.md                # Full documentation
├── bedrock_benchmark.ipynb      # Interactive Jupyter notebook
├── BEDROCK_SETUP_GUIDE.md       # Detailed setup guide
└── BEDROCK_QUICKSTART.md        # This file
```

## Common Use Cases

### Single Model Evaluation

```bash
python -m bedrock_evaluation.evaluate_bedrock \
    --model claude-3-5-sonnet \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --output_file outputs/claude_predictions.json
```

### Multi-Model Benchmark

```bash
python -m bedrock_evaluation.benchmark \
    --models nova-pro claude-3-5-sonnet mistral-large-2 \
    --data_file dataset/ehrsql/mimic_iii/valid.json \
    --output_dir outputs/benchmark \
    --limit 100
```

### Python API

```python
from bedrock_evaluation.sql_generator import SQLGenerator
from bedrock_evaluation.evaluate_bedrock import load_schema

# Initialize
generator = SQLGenerator(model_name="nova-pro")
schema = load_schema("dataset/ehrsql/tables.json", "mimic_iii")

# Generate SQL
sql = generator.generate_sql(
    question="What is the intake method of methimazole?",
    schema=schema
)
print(sql)
```

### Jupyter Notebook

```bash
jupyter notebook bedrock_benchmark.ipynb
```

## Supported Models

### Amazon Nova
- `nova-micro` - Fastest, most economical
- `nova-lite` - Balanced speed and accuracy
- `nova-pro` - Best accuracy

### Anthropic Claude
- `claude-3-haiku` - Fast and economical
- `claude-3-sonnet` - Balanced
- `claude-3-opus` - High accuracy
- `claude-3-5-sonnet` - Latest and best
- `claude-3-5-sonnet-v2` - Newest version

### Mistral
- `mistral-small` - Fast and economical
- `mistral-large` - High accuracy
- `mistral-large-2` - Latest version
- `mixtral-8x7b` - Mixture of experts

### Meta Llama
- `llama-3-2-11b` - Compact
- `llama-3-1-70b` - Large
- `llama-3-2-90b` - Largest

### AI21 Labs
- `jamba-1-5-mini` - Compact
- `jamba-1-5-large` - Large

### Cohere
- `cohere-command-r` - Standard
- `cohere-command-r-plus` - Enhanced

## Key Features

### Model-Specific Parameter Handling

The system automatically handles different parameter requirements:

```python
# Nova models use maxTokens, temperature, topP
# Claude models use similar parameters
# Mistral models may have different requirements
# Llama models use specific prompt formats
# All handled automatically!
```

### Reasoning Model Support

Supports both standard and reasoning models with appropriate parameter adjustments.

### API Flexibility

- **Converse API**: Modern unified interface (default)
- **InvokeModel API**: Legacy support with automatic fallback

### Error Handling

- Comprehensive error messages
- Automatic API fallback
- Credential validation
- Model availability checks

## Testing & Validation

Run tests to verify the system:

```bash
# Test all components
python bedrock_evaluation/test_system.py

# Test with example script
python bedrock_evaluation/example.py

# List available models
python -m bedrock_evaluation.evaluate_bedrock --list_models
```

## Documentation

- **Full Documentation**: `bedrock_evaluation/README.md` (13.7 KB)
- **Setup Guide**: `BEDROCK_SETUP_GUIDE.md` (7.5 KB)
- **Implementation Details**: `bedrock_evaluation/IMPLEMENTATION_SUMMARY.md` (9.3 KB)
- **Interactive Tutorial**: `bedrock_benchmark.ipynb` (Jupyter notebook)

## Next Steps

1. **Configure AWS**: Set up credentials and enable model access
2. **Test System**: Run `python bedrock_evaluation/test_system.py`
3. **Small Evaluation**: Test with `--limit 10`
4. **Choose Models**: Try different models to find best performer
5. **Full Evaluation**: Run on complete validation set
6. **Benchmarking**: Compare multiple models

## Troubleshooting

### No AWS credentials
```bash
aws configure
# or
export AWS_ACCESS_KEY_ID=your_key
export AWS_SECRET_ACCESS_KEY=your_secret
```

### Model access denied
1. Go to AWS Console → Amazon Bedrock
2. Click "Model access" → "Manage model access"
3. Enable desired models

### Rate limiting
- Use `--limit` to process smaller batches
- Add delays between requests
- Request quota increases in AWS Console

## Getting Help

- **Documentation**: See `bedrock_evaluation/README.md`
- **Examples**: Run `python bedrock_evaluation/example.py`
- **Tests**: Run `python bedrock_evaluation/test_system.py`
- **AWS Bedrock**: https://docs.aws.amazon.com/bedrock/
- **EHRSQL**: https://arxiv.org/abs/2301.07695

## Cost Considerations

- Start with economical models (Nova Micro, Claude Haiku)
- Use `--limit` to control costs during testing
- Monitor usage in AWS Console
- Scale up after validating functionality

## Success Checklist

- [ ] Dependencies installed (`pip install boto3 botocore`)
- [ ] AWS credentials configured (`aws configure`)
- [ ] Model access enabled in AWS Console
- [ ] System tests pass (`python bedrock_evaluation/test_system.py`)
- [ ] Can list models (`--list_models`)
- [ ] First evaluation runs successfully

---

**You're ready to start!** Run the test script to verify everything works:

```bash
python bedrock_evaluation/test_system.py
```

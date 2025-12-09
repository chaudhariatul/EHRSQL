"""Model configuration and registry for AWS Bedrock models"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from enum import Enum


class ModelFamily(Enum):
    """Supported model families on AWS Bedrock"""
    AMAZON_NOVA = "amazon-nova"
    ANTHROPIC_CLAUDE = "anthropic-claude"
    MISTRAL = "mistral"
    META_LLAMA = "meta-llama"
    AI21_LABS = "ai21-labs"
    COHERE = "cohere"


class ModelType(Enum):
    """Model types with different parameter requirements"""
    STANDARD = "standard"
    REASONING = "reasoning"


@dataclass
class ModelConfig:
    """Configuration for a specific model"""
    model_id: str
    family: ModelFamily
    model_type: ModelType
    display_name: str
    max_tokens: int = 4096
    temperature: float = 0.0
    top_p: float = 0.9
    additional_params: Dict[str, Any] = field(default_factory=dict)
    
    def get_inference_params(self) -> Dict[str, Any]:
        """Get inference parameters for the model"""
        params = {
            "maxTokens": self.max_tokens,
            "temperature": self.temperature,
            "topP": self.top_p,
        }
        
        # Add model-specific parameters
        if self.model_type == ModelType.REASONING:
            # Reasoning models may have different parameter structures
            # Remove standard parameters that don't apply
            params = {
                "maxTokens": self.max_tokens,
            }
        
        # Merge additional parameters
        params.update(self.additional_params)
        
        return params


# Model Registry with comprehensive AWS Bedrock models
MODEL_REGISTRY: Dict[str, ModelConfig] = {
    # Amazon Nova Models
    "nova-micro": ModelConfig(
        model_id="us.amazon.nova-micro-v1:0",
        family=ModelFamily.AMAZON_NOVA,
        model_type=ModelType.STANDARD,
        display_name="Amazon Nova Micro",
        max_tokens=5000,
    ),
    "nova-lite": ModelConfig(
        model_id="us.amazon.nova-lite-v1:0",
        family=ModelFamily.AMAZON_NOVA,
        model_type=ModelType.STANDARD,
        display_name="Amazon Nova Lite",
        max_tokens=5000,
    ),
    "nova-pro": ModelConfig(
        model_id="us.amazon.nova-pro-v1:0",
        family=ModelFamily.AMAZON_NOVA,
        model_type=ModelType.STANDARD,
        display_name="Amazon Nova Pro",
        max_tokens=5000,
    ),
    
    # Anthropic Claude Models
    "claude-3-5-sonnet-v2": ModelConfig(
        model_id="us.anthropic.claude-3-5-sonnet-20241022-v2:0",
        family=ModelFamily.ANTHROPIC_CLAUDE,
        model_type=ModelType.STANDARD,
        display_name="Claude 3.5 Sonnet v2",
        max_tokens=4096,
    ),
    "claude-3-5-sonnet": ModelConfig(
        model_id="anthropic.claude-3-5-sonnet-20240620-v1:0",
        family=ModelFamily.ANTHROPIC_CLAUDE,
        model_type=ModelType.STANDARD,
        display_name="Claude 3.5 Sonnet",
        max_tokens=4096,
    ),
    "claude-3-opus": ModelConfig(
        model_id="anthropic.claude-3-opus-20240229-v1:0",
        family=ModelFamily.ANTHROPIC_CLAUDE,
        model_type=ModelType.STANDARD,
        display_name="Claude 3 Opus",
        max_tokens=4096,
    ),
    "claude-3-sonnet": ModelConfig(
        model_id="anthropic.claude-3-sonnet-20240229-v1:0",
        family=ModelFamily.ANTHROPIC_CLAUDE,
        model_type=ModelType.STANDARD,
        display_name="Claude 3 Sonnet",
        max_tokens=4096,
    ),
    "claude-3-haiku": ModelConfig(
        model_id="anthropic.claude-3-haiku-20240307-v1:0",
        family=ModelFamily.ANTHROPIC_CLAUDE,
        model_type=ModelType.STANDARD,
        display_name="Claude 3 Haiku",
        max_tokens=4096,
    ),
    
    # Mistral Models
    "mistral-large-2": ModelConfig(
        model_id="mistral.mistral-large-2407-v1:0",
        family=ModelFamily.MISTRAL,
        model_type=ModelType.STANDARD,
        display_name="Mistral Large 2",
        max_tokens=8192,
    ),
    "mistral-large": ModelConfig(
        model_id="mistral.mistral-large-2402-v1:0",
        family=ModelFamily.MISTRAL,
        model_type=ModelType.STANDARD,
        display_name="Mistral Large",
        max_tokens=8192,
    ),
    "mistral-small": ModelConfig(
        model_id="mistral.mistral-small-2402-v1:0",
        family=ModelFamily.MISTRAL,
        model_type=ModelType.STANDARD,
        display_name="Mistral Small",
        max_tokens=8192,
    ),
    "mixtral-8x7b": ModelConfig(
        model_id="mistral.mixtral-8x7b-instruct-v0:1",
        family=ModelFamily.MISTRAL,
        model_type=ModelType.STANDARD,
        display_name="Mixtral 8x7B Instruct",
        max_tokens=4096,
    ),
    
    # Meta Llama Models
    "llama-3-2-90b": ModelConfig(
        model_id="us.meta.llama3-2-90b-instruct-v1:0",
        family=ModelFamily.META_LLAMA,
        model_type=ModelType.STANDARD,
        display_name="Meta Llama 3.2 90B Instruct",
        max_tokens=4096,
    ),
    "llama-3-2-11b": ModelConfig(
        model_id="us.meta.llama3-2-11b-instruct-v1:0",
        family=ModelFamily.META_LLAMA,
        model_type=ModelType.STANDARD,
        display_name="Meta Llama 3.2 11B Instruct",
        max_tokens=4096,
    ),
    "llama-3-1-70b": ModelConfig(
        model_id="meta.llama3-1-70b-instruct-v1:0",
        family=ModelFamily.META_LLAMA,
        model_type=ModelType.STANDARD,
        display_name="Meta Llama 3.1 70B Instruct",
        max_tokens=4096,
    ),
    
    # AI21 Labs Models
    "jamba-1-5-large": ModelConfig(
        model_id="ai21.jamba-1-5-large-v1:0",
        family=ModelFamily.AI21_LABS,
        model_type=ModelType.STANDARD,
        display_name="AI21 Jamba 1.5 Large",
        max_tokens=4096,
    ),
    "jamba-1-5-mini": ModelConfig(
        model_id="ai21.jamba-1-5-mini-v1:0",
        family=ModelFamily.AI21_LABS,
        model_type=ModelType.STANDARD,
        display_name="AI21 Jamba 1.5 Mini",
        max_tokens=4096,
    ),
    
    # Cohere Models
    "cohere-command-r-plus": ModelConfig(
        model_id="cohere.command-r-plus-v1:0",
        family=ModelFamily.COHERE,
        model_type=ModelType.STANDARD,
        display_name="Cohere Command R+",
        max_tokens=4096,
    ),
    "cohere-command-r": ModelConfig(
        model_id="cohere.command-r-v1:0",
        family=ModelFamily.COHERE,
        model_type=ModelType.STANDARD,
        display_name="Cohere Command R",
        max_tokens=4096,
    ),
}


def get_model_config(model_name: str) -> ModelConfig:
    """Get model configuration by name"""
    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_name}. Available models: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[model_name]


def list_available_models() -> List[str]:
    """List all available model names"""
    return list(MODEL_REGISTRY.keys())


def list_models_by_family(family: ModelFamily) -> List[str]:
    """List models by family"""
    return [
        name for name, config in MODEL_REGISTRY.items()
        if config.family == family
    ]


def get_model_families() -> List[str]:
    """Get list of all model families"""
    return [family.value for family in ModelFamily]

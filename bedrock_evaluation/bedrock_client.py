"""AWS Bedrock client for model inference"""

import json
import boto3
from typing import Dict, Any, Optional, List
from botocore.exceptions import ClientError

from .model_config import ModelConfig, ModelFamily


class BedrockClient:
    """Client for invoking AWS Bedrock models"""
    
    def __init__(self, region_name: str = "us-east-1"):
        """Initialize Bedrock client
        
        Args:
            region_name: AWS region name
        """
        self.region_name = region_name
        self.client = boto3.client(
            service_name='bedrock-runtime',
            region_name=region_name
        )
    
    def _format_messages_for_converse(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> tuple:
        """Format messages for Converse API
        
        Args:
            system_prompt: System instruction
            user_prompt: User message
            
        Returns:
            Tuple of (messages, system)
        """
        messages = [
            {
                "role": "user",
                "content": [{"text": user_prompt}]
            }
        ]
        
        system = [{"text": system_prompt}] if system_prompt else []
        
        return messages, system
    
    def _format_prompt_for_model(
        self,
        model_config: ModelConfig,
        system_prompt: str,
        user_prompt: str
    ) -> str:
        """Format prompt for legacy models that don't use Converse API
        
        Args:
            model_config: Model configuration
            system_prompt: System instruction
            user_prompt: User message
            
        Returns:
            Formatted prompt string
        """
        # For models that need legacy prompt formats
        if system_prompt:
            return f"{system_prompt}\n\n{user_prompt}"
        return user_prompt
    
    def invoke_model_converse(
        self,
        model_config: ModelConfig,
        system_prompt: str,
        user_prompt: str,
        **kwargs
    ) -> str:
        """Invoke model using Converse API (recommended for most models)
        
        Args:
            model_config: Model configuration
            system_prompt: System instruction
            user_prompt: User message
            **kwargs: Additional parameters to override model config
            
        Returns:
            Model response text
        """
        messages, system = self._format_messages_for_converse(system_prompt, user_prompt)
        
        # Get inference parameters
        inference_config = model_config.get_inference_params()
        
        # Override with any provided kwargs
        for key in ['maxTokens', 'temperature', 'topP']:
            if key in kwargs:
                inference_config[key] = kwargs[key]
        
        try:
            response = self.client.converse(
                modelId=model_config.model_id,
                messages=messages,
                system=system,
                inferenceConfig=inference_config
            )
            
            # Extract text from response
            output = response['output']
            if 'message' in output:
                content = output['message']['content']
                if content and len(content) > 0:
                    return content[0]['text']
            
            return ""
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            error_message = e.response['Error']['Message']
            raise RuntimeError(
                f"Bedrock API error ({error_code}): {error_message}"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to invoke model: {str(e)}")
    
    def invoke_model_legacy(
        self,
        model_config: ModelConfig,
        system_prompt: str,
        user_prompt: str,
        **kwargs
    ) -> str:
        """Invoke model using legacy InvokeModel API
        
        Args:
            model_config: Model configuration
            system_prompt: System instruction
            user_prompt: User message
            **kwargs: Additional parameters
            
        Returns:
            Model response text
        """
        # Format body based on model family
        body = self._create_request_body(
            model_config,
            system_prompt,
            user_prompt,
            **kwargs
        )
        
        try:
            response = self.client.invoke_model(
                modelId=model_config.model_id,
                body=json.dumps(body)
            )
            
            response_body = json.loads(response['body'].read())
            
            # Extract text based on model family
            return self._extract_response_text(model_config, response_body)
            
        except ClientError as e:
            error_code = e.response['Error']['Code']
            error_message = e.response['Error']['Message']
            raise RuntimeError(
                f"Bedrock API error ({error_code}): {error_message}"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to invoke model: {str(e)}")
    
    def _create_request_body(
        self,
        model_config: ModelConfig,
        system_prompt: str,
        user_prompt: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Create request body for legacy API based on model family"""
        inference_params = model_config.get_inference_params()
        
        # Override with kwargs
        for key, value in kwargs.items():
            inference_params[key] = value
        
        if model_config.family == ModelFamily.ANTHROPIC_CLAUDE:
            # Anthropic format
            prompt = f"\n\nHuman: {system_prompt}\n\n{user_prompt}\n\nAssistant:"
            return {
                "prompt": prompt,
                "max_tokens_to_sample": inference_params.get('maxTokens', 4096),
                "temperature": inference_params.get('temperature', 0.0),
                "top_p": inference_params.get('topP', 0.9),
            }
        
        elif model_config.family == ModelFamily.META_LLAMA:
            # Llama format
            prompt = f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"
            return {
                "prompt": prompt,
                "max_gen_len": inference_params.get('maxTokens', 4096),
                "temperature": inference_params.get('temperature', 0.0),
                "top_p": inference_params.get('topP', 0.9),
            }
        
        elif model_config.family == ModelFamily.MISTRAL:
            # Mistral format
            prompt = f"<s>[INST] {system_prompt}\n\n{user_prompt} [/INST]"
            return {
                "prompt": prompt,
                "max_tokens": inference_params.get('maxTokens', 4096),
                "temperature": inference_params.get('temperature', 0.0),
                "top_p": inference_params.get('topP', 0.9),
            }
        
        else:
            # Generic format
            prompt = self._format_prompt_for_model(model_config, system_prompt, user_prompt)
            return {
                "prompt": prompt,
                **inference_params
            }
    
    def _extract_response_text(
        self,
        model_config: ModelConfig,
        response_body: Dict[str, Any]
    ) -> str:
        """Extract text from response body based on model family"""
        if model_config.family == ModelFamily.ANTHROPIC_CLAUDE:
            return response_body.get('completion', '')
        
        elif model_config.family == ModelFamily.META_LLAMA:
            return response_body.get('generation', '')
        
        elif model_config.family == ModelFamily.MISTRAL:
            outputs = response_body.get('outputs', [])
            if outputs:
                return outputs[0].get('text', '')
            return ''
        
        else:
            # Try common response fields
            for field in ['completion', 'text', 'generation', 'output']:
                if field in response_body:
                    return response_body[field]
            
            # Try outputs array
            if 'outputs' in response_body:
                outputs = response_body['outputs']
                if outputs and len(outputs) > 0:
                    return outputs[0].get('text', '')
            
            return str(response_body)
    
    def invoke_model(
        self,
        model_config: ModelConfig,
        system_prompt: str,
        user_prompt: str,
        use_converse: bool = True,
        **kwargs
    ) -> str:
        """Invoke a Bedrock model
        
        Args:
            model_config: Model configuration
            system_prompt: System instruction
            user_prompt: User message
            use_converse: Whether to use Converse API (recommended)
            **kwargs: Additional parameters
            
        Returns:
            Model response text
        """
        if use_converse:
            try:
                return self.invoke_model_converse(
                    model_config,
                    system_prompt,
                    user_prompt,
                    **kwargs
                )
            except Exception as e:
                # Fallback to legacy API if Converse fails
                print(f"Converse API failed, falling back to legacy API: {str(e)}")
                return self.invoke_model_legacy(
                    model_config,
                    system_prompt,
                    user_prompt,
                    **kwargs
                )
        else:
            return self.invoke_model_legacy(
                model_config,
                system_prompt,
                user_prompt,
                **kwargs
            )

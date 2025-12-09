"""SQL generation using AWS Bedrock models"""

import re
from typing import Dict, Any, Optional

from .bedrock_client import BedrockClient
from .model_config import get_model_config, ModelConfig
from .prompt_templates import get_system_prompt, create_user_prompt


class SQLGenerator:
    """Generate SQL queries from natural language using Bedrock models"""
    
    def __init__(
        self,
        model_name: str,
        region_name: str = "us-east-1",
        use_converse: bool = True
    ):
        """Initialize SQL generator
        
        Args:
            model_name: Name of the model from model registry
            region_name: AWS region
            use_converse: Whether to use Converse API
        """
        self.model_config = get_model_config(model_name)
        self.client = BedrockClient(region_name=region_name)
        self.use_converse = use_converse
        self.system_prompt = get_system_prompt()
    
    def generate_sql(
        self,
        question: str,
        schema: Dict[str, Any],
        include_examples: bool = True,
        **kwargs
    ) -> str:
        """Generate SQL query from natural language question
        
        Args:
            question: Natural language question
            schema: Database schema dictionary
            include_examples: Whether to include few-shot examples
            **kwargs: Additional parameters for model invocation
            
        Returns:
            Generated SQL query (or 'null' if unanswerable)
        """
        # Create prompt
        user_prompt = create_user_prompt(
            question=question,
            schema=schema,
            include_examples=include_examples
        )
        
        # Invoke model
        response = self.client.invoke_model(
            model_config=self.model_config,
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            use_converse=self.use_converse,
            **kwargs
        )
        
        # Post-process response
        sql = self._extract_sql(response)
        
        return sql
    
    def _extract_sql(self, response: str) -> str:
        """Extract SQL query from model response
        
        Args:
            response: Raw model response
            
        Returns:
            Cleaned SQL query
        """
        # Remove markdown code blocks if present
        sql = response.strip()
        
        # Remove ```sql or ``` markers
        sql = re.sub(r'^```sql\s*', '', sql, flags=re.IGNORECASE)
        sql = re.sub(r'^```\s*', '', sql)
        sql = re.sub(r'\s*```$', '', sql)
        
        # Remove any explanation after the query
        # Look for common patterns that indicate explanation text
        lines = sql.split('\n')
        sql_lines = []
        for line in lines:
            stripped = line.strip()
            # Stop at explanation markers
            if any(stripped.lower().startswith(marker) for marker in [
                'explanation:', 'note:', 'this query', 'the query',
                'here is', 'here\'s', 'i\'ve', 'i have'
            ]):
                break
            sql_lines.append(line)
        
        sql = '\n'.join(sql_lines).strip()
        
        # If response is variations of "null", "n/a", "not answerable", normalize to "null"
        lower_sql = sql.lower()
        if any(marker in lower_sql for marker in ['not answerable', 'unanswerable', 'cannot answer']):
            return 'null'
        
        # Handle case where only "null" or "n/a" is returned
        if lower_sql in ['null', 'n/a', 'na', 'none']:
            return 'null'
        
        return sql
    
    def batch_generate(
        self,
        questions: list,
        schema: Dict[str, Any],
        include_examples: bool = True,
        **kwargs
    ) -> Dict[str, str]:
        """Generate SQL for multiple questions
        
        Args:
            questions: List of question dictionaries with 'id' and 'question' keys
            schema: Database schema
            include_examples: Whether to include few-shot examples
            **kwargs: Additional parameters
            
        Returns:
            Dictionary mapping question IDs to generated SQL
        """
        results = {}
        
        for item in questions:
            question_id = item['id']
            question_text = item['question']
            
            try:
                sql = self.generate_sql(
                    question=question_text,
                    schema=schema,
                    include_examples=include_examples,
                    **kwargs
                )
                results[question_id] = sql
            except Exception as e:
                print(f"Error generating SQL for question {question_id}: {str(e)}")
                results[question_id] = 'null'
        
        return results


def create_generator(model_name: str, **kwargs) -> SQLGenerator:
    """Factory function to create SQL generator
    
    Args:
        model_name: Name of the model
        **kwargs: Additional arguments for SQLGenerator
        
    Returns:
        SQLGenerator instance
    """
    return SQLGenerator(model_name=model_name, **kwargs)

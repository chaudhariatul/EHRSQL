"""Prompt templates for text-to-SQL generation"""


def get_system_prompt() -> str:
    """Get system prompt for text-to-SQL task"""
    return """You are an expert SQL query generator specialized in Electronic Health Records (EHR) databases. Your task is to convert natural language questions into accurate SQL queries.

Key Guidelines:
1. Generate ONLY the SQL query without any explanation or additional text
2. Use the provided database schema to understand table and column names
3. Handle time-related queries carefully, considering the current_time placeholder
4. For unanswerable questions (those requiring information not present in the database), return exactly: null
5. Ensure queries are syntactically correct and executable
6. Use appropriate SQL clauses (SELECT, WHERE, JOIN, GROUP BY, ORDER BY, etc.)
7. Handle aggregations, subqueries, and complex joins when needed
8. Be precise with column and table names as they appear in the schema"""


def format_schema_description(schema: dict) -> str:
    """Format database schema for prompt
    
    Args:
        schema: Database schema dictionary from tables.json
        
    Returns:
        Formatted schema description
    """
    db_id = schema.get('db_id', '')
    table_names = schema.get('table_names', [])
    column_names = schema.get('column_names', [])
    column_types = schema.get('column_types', [])
    primary_keys = schema.get('primary_keys', [])
    foreign_keys = schema.get('foreign_keys', [])
    
    schema_text = f"Database: {db_id}\n\n"
    
    # Group columns by table
    tables_info = {}
    for idx, (table_idx, col_name) in enumerate(column_names):
        if table_idx not in tables_info:
            table_name = table_names[table_idx] if table_idx < len(table_names) else "unknown"
            tables_info[table_idx] = {
                'name': table_name,
                'columns': []
            }
        
        col_type = column_types[idx] if idx < len(column_types) else "unknown"
        is_primary = "PRIMARY KEY" if (idx in primary_keys) else ""
        
        tables_info[table_idx]['columns'].append({
            'name': col_name,
            'type': col_type,
            'primary': is_primary,
            'index': idx
        })
    
    # Format tables
    schema_text += "Tables and Columns:\n"
    for table_idx in sorted(tables_info.keys()):
        table_info = tables_info[table_idx]
        schema_text += f"\n{table_info['name']}:\n"
        for col in table_info['columns']:
            pk_marker = f" ({col['primary']})" if col['primary'] else ""
            schema_text += f"  - {col['name']} ({col['type']}){pk_marker}\n"
    
    # Format foreign keys
    if foreign_keys:
        schema_text += "\nForeign Keys:\n"
        for fk in foreign_keys:
            if len(fk) >= 2:
                col1_idx, col2_idx = fk[0], fk[1]
                if col1_idx < len(column_names) and col2_idx < len(column_names):
                    table1_idx, col1_name = column_names[col1_idx]
                    table2_idx, col2_name = column_names[col2_idx]
                    table1_name = table_names[table1_idx] if table1_idx < len(table_names) else "unknown"
                    table2_name = table_names[table2_idx] if table2_idx < len(table_names) else "unknown"
                    schema_text += f"  - {table1_name}.{col1_name} -> {table2_name}.{col2_name}\n"
    
    return schema_text


def create_user_prompt(
    question: str,
    schema: dict,
    include_examples: bool = True
) -> str:
    """Create user prompt for SQL generation
    
    Args:
        question: Natural language question
        schema: Database schema
        include_examples: Whether to include few-shot examples
        
    Returns:
        Formatted user prompt
    """
    schema_desc = format_schema_description(schema)
    
    prompt = f"{schema_desc}\n\n"
    
    if include_examples:
        prompt += """Examples:

Question: What is the intake method of methimazole?
SQL: SELECT DISTINCT prescriptions.route FROM prescriptions WHERE prescriptions.drug = 'methimazole'

Question: How many patients are there in total?
SQL: SELECT COUNT(DISTINCT patients.subject_id) FROM patients

Question: What are the top 5 most frequent diagnoses?
SQL: SELECT diagnoses_icd.icd9_code, COUNT(*) as frequency FROM diagnoses_icd GROUP BY diagnoses_icd.icd9_code ORDER BY frequency DESC LIMIT 5

Question: Tell me what medicine to use to relieve a headache in hypertensive patients.
SQL: null

"""
    
    prompt += f"Question: {question}\nSQL:"
    
    return prompt


def create_user_prompt_with_schema_only(
    question: str,
    schema_text: str
) -> str:
    """Create minimal user prompt with pre-formatted schema
    
    Args:
        question: Natural language question
        schema_text: Pre-formatted schema description
        
    Returns:
        User prompt
    """
    return f"{schema_text}\n\nQuestion: {question}\nSQL:"

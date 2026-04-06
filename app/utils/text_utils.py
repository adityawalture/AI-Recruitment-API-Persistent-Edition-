import re

def clean_text(text: str) -> str:
    """
    Cleans the input text by removing extra whitespaces,
    stripping newlines, and basic normalization.
    """
    if not text:
        return ""
    
    # Remove excessive newlines and tabs
    text = re.sub(r'[\r\n\t]+', ' ', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def extract_json_safe(text: str) -> str:
    """
    Extracts content inside curly braces if the LLM sometimes wraps JSON in markdown.
    """
    if not text:
        return ""
    
    match = re.search(r'(\{.*\})', text, re.DOTALL)
    if match:
        return match.group(1)
    return text

import httpx
import json
import logging
from typing import Dict, Any, Optional
from app.core.config import settings

logger = logging.getLogger(__name__)

async def call_llm(prompt: str, model: Optional[str] = None) -> Dict[str, Any]:
    """
    Calls Ollama LLM and parses the response as JSON.
    Includes fallback handling for parsing failures.
    """
    model = model or settings.OLLAMA_MODEL
    url = f"{settings.OLLAMA_BASE_URL}/api/generate"
    
    payload = {
        "model": model,
        "prompt": f"{prompt}\n\nPlease respond ONLY with a valid JSON object.",
        "stream": False,
        "format": "json"
    }

    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            result = response.json()
            
            # The actual text response from Ollama is in the 'response' field
            raw_text = result.get("response", "")
            return json.loads(raw_text)
            
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse LLM response as JSON: {e}")
        # Return a fallback structured dictionary if JSON parsing fails
        return {
            "error": "Failed to parse LLM response",
            "raw_response": raw_text if 'raw_text' in locals() else None
        }
    except Exception as e:
        logger.error(f"Error calling LLM: {e}")
        return {"error": str(e)}

def format_prompt(template: str, **kwargs) -> str:
    """Utility to format prompts with provided variables."""
    return template.format(**kwargs)

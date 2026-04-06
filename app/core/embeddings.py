from sentence_transformers import SentenceTransformer, util
import torch
import logging

logger = logging.getLogger(__name__)

# Initialize the model globally for efficiency
try:
    model = SentenceTransformer('all-MiniLM-L6-v2')
except Exception as e:
    logger.error(f"Failed to load sentence-transformer model: {e}")
    model = None

def compute_similarity(text1: str, text2: str) -> float:
    """
    Computes the cosine similarity between two strings.
    If either string is empty, returns 0.0.
    """
    if not text1 or not text2 or model is None:
        return 0.0
    
    # Compute embeddings
    emb1 = model.encode(text1, convert_to_tensor=True)
    emb2 = model.encode(text2, convert_to_tensor=True)
    
    # Compute cosine similarity
    similarity = util.pytorch_cos_sim(emb1, emb2)
    return float(similarity.item())

def get_max_similarity(text: str, list_of_texts: list[str]) -> float:
    """
    Computes the maximum similarity between a text and a list of texts.
    Useful for duplicate detection.
    """
    if not text or not list_of_texts or model is None:
        return 0.0
    
    # Compute embeddings
    text_emb = model.encode(text, convert_to_tensor=True)
    list_embs = model.encode(list_of_texts, convert_to_tensor=True)
    
    # Compute cosine similarity against all entries
    similarities = util.pytorch_cos_sim(text_emb, list_embs)
    return float(torch.max(similarities).item())

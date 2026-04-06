from app.models.schemas import FraudRequest, FraudResponse
from app.core.llm import call_llm
from app.core.embeddings import get_max_similarity
from app.core.vector_db import vector_store
from app.utils.text_utils import clean_text
import logging

logger = logging.getLogger(__name__)

async def detect_suspicious(req: FraudRequest) -> FraudResponse:
    """
    Detects potential fraud or duplication by comparing a resume string 
    against existing profiles and using LLM for indicator analysis.
    Auto-registers the new profile in the FAISS vector database.
    """
    resume_cleaned = clean_text(req.resume_text)
    
    # 1. Similarity check
    duplicate_score = 0.0
    
    # Check against manually provided profiles (passed in request)
    if req.existing_profiles:
        duplicate_score = get_max_similarity(resume_cleaned, req.existing_profiles)
    
    # Check against persistent FAISS index
    persistent_score, _ = vector_store.search(resume_cleaned, k=1)
    duplicate_score = max(duplicate_score, persistent_score)
    
    # Determine the status based on threshold (default 0.95)
    threshold = req.config.get("duplicate_threshold", 0.95)
    is_duplicate = duplicate_score >= threshold
    
    # 2. LLM Indicator detection (Skip if exact duplicate to save tokens)
    if duplicate_score < 0.99:
        fraud_prompt = f"""
        Analyze the following resume text for suspicious indicators. 
        Look for: 
        - Unrealistic job dates or overlapping tenures
        - Contradictory information
        - Highly repetitive or AI-sounding boilerplate
        - Missing project details or vague descriptions
        
        Resume Text: {resume_cleaned}
        
        Provide a JSON response with:
        - suspicion_score: float (0.0 to 1.0)
        - indicators: list of strings (reasons for suspicion)
        - reasoning: brief explanation
        """
        
        llm_result = await call_llm(fraud_prompt)
        suspicion_score = float(llm_result.get("suspicion_score", 0.0))
        indicators = llm_result.get("indicators", [])
        reasoning = llm_result.get("reasoning", "No specific suspicious patterns detected.")
    else:
        # If it's an exact duplicate, we automatically flag high suspicion
        suspicion_score = max(0.9, duplicate_score)
        indicators = ["Duplicate Profile Detected", "Exact match found in candidate history."]
        reasoning = "This candidate is a near-exact match for a previously registered profile."
    
    # 3. Auto-Registration
    # Automatically add to persistent storage for future checks
    # Wrap in try-except to ensure analysis result is returned even if DB fails
    try:
        vector_store.add_profile(resume_cleaned, metadata={"source": "auto_registration"})
    except Exception as e:
        logger.error(f"Failed to auto-register profile: {e}")
    
    # 4. Assemble Response
    return FraudResponse(
        suspicion_score=suspicion_score,
        duplicate_score=duplicate_score,
        is_duplicate=is_duplicate,
        duplicate_threshold=threshold,
        indicators=indicators,
        reasoning=reasoning
    )

from app.models.schemas import CandidateRequest, CandidateResponse
from app.core.llm import call_llm, format_prompt
from app.core.embeddings import compute_similarity
from app.core.config import get_client_config
from app.utils.text_utils import clean_text
import logging

logger = logging.getLogger(__name__)

async def analyze_candidate(req: CandidateRequest) -> CandidateResponse:
    """
    Analyzes a candidate's resume against an optional job description.
    Uses LLM for qualitative analysis and embeddings for quantitative score.
    """
    # 1. Component Configuration
    client_id = req.config.get("client_id", "default")
    config = get_client_config(client_id)
    
    # Merge dynamic config from request if provided
    config.update(req.config)
    
    # 2. Text Preparation
    resume_cleaned = clean_text(req.resume_text)
    jd_cleaned = clean_text(req.job_description) if req.job_description else None
    
    # 3. Match Score Calculation
    match_score = None
    if jd_cleaned:
        match_score = compute_similarity(resume_cleaned, jd_cleaned)
    
    # 4. LLM Analysis
    prompt_template = config.get("prompt_template", "Analyze the following resume: {resume_text}")
    
    analysis_prompt = format_prompt(
        prompt_template, 
        resume_text=resume_cleaned
    )
    
    if jd_cleaned:
        analysis_prompt += f"\n\nCompare it against this Job Description: {jd_cleaned}"
    
    analysis_prompt += """
    Provide a JSON response with:
    - summary: A brief candidate summary
    - skills: List of detected skills
    - strengths: List of key strengths
    - gaps: List of missing requirements or gaps
    - recommendation: Final hiring recommendation
    """
    
    # Call standard LLM abstraction
    llm_result = await call_llm(analysis_prompt)
    
    # 5. Assemble Response
    return CandidateResponse(
        summary=llm_result.get("summary", "No summary available."),
        skills=llm_result.get("skills", []),
        match_score=match_score,
        strengths=llm_result.get("strengths", []),
        gaps=llm_result.get("gaps", []),
        recommendation=llm_result.get("recommendation", "Review required.")
    )

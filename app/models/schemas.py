from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union

class CandidateRequest(BaseModel):
    resume_text: str = Field(..., description="The full text of the candidate's resume.")
    job_description: Optional[str] = Field(None, description="The job description to match against.")
    config: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Client-specific configuration overrides.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "resume_text": "Aditya Walture\nAI & Data Engineer\nadityawalture29@gmail.com\n\nSummary\nAI & Data Engineer with around 2 years of experience in building end-to-end machine learning systems using Python, NLP, and deep learning. Skilled in developing LLM-powered automation applications.",
                    "job_description": "We are seeking a motivated AI Developer Intern to join our innovative team. Strong programming skills in Python and basic understanding of machine learning concepts are required.",
                    "config": {}
                }
            ]
        }
    }

class CandidateResponse(BaseModel):
    summary: str
    skills: List[str]
    match_score: Optional[float]
    strengths: List[str]
    gaps: List[str]
    recommendation: Union[str, Dict[str, Any]]

class FraudRequest(BaseModel):
    resume_text: str = Field(..., description="The resume text to check for fraud or duplication.")
    existing_profiles: Optional[List[str]] = Field(default_factory=list, description="A list of existing profiles to compare against.")
    config: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Client-specific configuration overrides.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "resume_text": "Generic Software Engineer Profile with copied content.",
                    "existing_profiles": ["Existing profile content with identical phrasing..."],
                    "config": {}
                }
            ]
        }
    }

class FraudResponse(BaseModel):
    suspicion_score: float
    duplicate_score: float
    is_duplicate: bool
    duplicate_threshold: float
    indicators: List[str]
    reasoning: str

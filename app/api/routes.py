import json
from fastapi import APIRouter, HTTPException, Depends, Body, Form
from typing import Optional, List, Dict, Any
from app.models.schemas import CandidateRequest, CandidateResponse, FraudRequest, FraudResponse
from app.services.candidate_service import analyze_candidate
from app.services.fraud_service import detect_suspicious
import logging

# Configure logger
logger = logging.getLogger(__name__)

# Initialize router
router = APIRouter()

@router.post("/candidate-intelligence", response_model=CandidateResponse)
async def post_candidate_intelligence(
    resume_text: str = Form(..., description="The full text of the candidate's resume."),
    job_description: Optional[str] = Form(None, description="The job description to match against."),
    config: Optional[str] = Form(None, description="Optional configuration as a JSON string.")
):
    """
    Endpoint for candidate intelligence and matching score.
    """
    try:
        config_dict = {}
        if config:
            try:
                config_dict = json.loads(config)
            except json.JSONDecodeError:
                logger.warning(f"Failed to parse config JSON: {config}")

        request = CandidateRequest(
            resume_text=resume_text,
            job_description=job_description,
            config=config_dict
        )
        logger.info(f"Received candidate analysis request for resume: {request.resume_text[:50]}...")
        result = await analyze_candidate(request)
        return result
    except Exception as e:
        logger.error(f"Error in candidate-intelligence endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/fraud-detection", response_model=FraudResponse)
async def post_fraud_detection(
    resume_text: str = Form(..., description="The resume text to check for fraud or duplication."),
    existing_profiles: Optional[str] = Form(None, description="A list of existing profiles to compare against (JSON array string)."),
    config: Optional[str] = Form(None, description="Optional configuration as a JSON string.")
):
    """
    Endpoint for fraud detection and duplicate profile checks.
    """
    try:
        profiles_list = []
        if existing_profiles:
            try:
                profiles_list = json.loads(existing_profiles)
                if not isinstance(profiles_list, list):
                    profiles_list = [str(profiles_list)]
            except json.JSONDecodeError:
                profiles_list = [existing_profiles]

        config_dict = {}
        if config:
            try:
                config_dict = json.loads(config)
            except json.JSONDecodeError:
                logger.warning(f"Failed to parse config JSON: {config}")

        request = FraudRequest(
            resume_text=resume_text,
            existing_profiles=profiles_list,
            config=config_dict
        )
        logger.info(f"Received fraud detection request for resume: {request.resume_text[:50]}...")
        result = await detect_suspicious(request)
        return result
    except Exception as e:
        logger.error(f"Error in fraud-detection endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

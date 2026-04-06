from fastapi import FastAPI
from app.api.routes import router as api_router
from app.core.config import settings
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered recruitment backend for candidate intelligence and fraud detection.",
    version="1.0.0",
    swagger_ui_parameters={
        "defaultModelExpandDepth": 3,
        "docExpansion": "list",
        "persistAuthorization": True,
        "syntaxHighlight.theme": "monokai"
    }
)

# Connect Routes
app.include_router(api_router, prefix="/api")

@app.get("/")
async def root():
    """
    Health check endpoint.
    """
    return {
        "message": f"Welcome to the {settings.APP_NAME}",
        "status": "Running",
        "documentation": "/docs"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

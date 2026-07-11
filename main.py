from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from model import ClinicalNER


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExtractionRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=5000)


class EntitySchema(BaseModel):
    entity: str
    label: str
    confidence: float


class ExtractionResponse(BaseModel):
    status: str
    entities: list[EntitySchema]


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting ClinicalNER model loading")
    app.state.ner_engine = ClinicalNER()
    logger.info("ClinicalNER model loaded successfully")
    yield


app = FastAPI(title="EHR Entity Extractor", lifespan=lifespan)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "EHR Entity Extractor service"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.post("/extract/")
def extract_entities(request: Request, payload: ExtractionRequest) -> ExtractionResponse:
    logger.info("Extraction request started")
    try:
        engine: ClinicalNER = request.app.state.ner_engine
        extracted_entities = engine.extract(payload.text)
        logger.info("Extraction request completed successfully")
        return ExtractionResponse(status="success", entities=extracted_entities)
    except Exception as e:
        logger.error("Inference failed", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Internal server error during extraction.",
        ) from e


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
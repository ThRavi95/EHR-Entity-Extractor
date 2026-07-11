from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model import ClinicalNER


class ExtractionRequest(BaseModel):
    text: str


app = FastAPI(title="EHR Entity Extractor")
ner_engine = ClinicalNER()


@app.post("/extract/")
def extract_entities(request: ExtractionRequest) -> dict[str, object]:
    try:
        extracted_entities = ner_engine.extract(request.text)
        return {"status": "success", "entities": extracted_entities}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
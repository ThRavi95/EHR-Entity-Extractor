from __future__ import annotations

from typing import TypedDict, cast

import torch
from transformers import pipeline


class EntitySchemaDict(TypedDict):
    entity: str
    label: str
    confidence: float


class PipelineEntityDict(TypedDict, total=False):
    word: str
    entity_group: str
    entity: str
    score: float


class ClinicalNER:
    def __init__(self) -> None:
        device_map = "auto" if torch.cuda.is_available() else None
        model_kwargs: dict[str, object] = {"low_cpu_mem_usage": True}
        if torch.cuda.is_available():
            model_kwargs["torch_dtype"] = torch.float16

        self.ner_pipeline = pipeline(
            task="token-classification",
            model="blaze999/Medical-NER",
            aggregation_strategy="simple",
            device_map=device_map,
            model_kwargs=model_kwargs,
        )

    def extract(self, text: str) -> list[EntitySchemaDict]:
        entities: list[PipelineEntityDict] = cast(list[PipelineEntityDict], self.ner_pipeline(text))
        cleaned_entities: list[EntitySchemaDict] = []

        for entity in entities:
            entity_text = entity.get("word", "")
            entity_label = entity.get("entity_group") or entity.get("entity") or ""
            confidence = round(float(entity.get("score", 0.0)), 4)

            # Remove subword markers produced by tokenization so the entity text is readable.
            # This keeps the API output aligned with downstream clinical text consumers.
            cleaned_entity = entity_text.replace(" ##", "").replace("##", "").strip()

            # Normalize the model output into the stable response contract expected by the API.
            response_entity: EntitySchemaDict = {
                "entity": cleaned_entity,
                "label": entity_label,
                "confidence": confidence,
            }
            cleaned_entities.append(response_entity)

        return cleaned_entities
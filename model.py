from __future__ import annotations

from typing import Any

from transformers import pipeline


class ClinicalNER:
    def __init__(self) -> None:
        self.ner_pipeline = pipeline(
            task="token-classification",
            model="dslim/bert-base-NER",
            aggregation_strategy="simple",
        )

    def extract(self, text: str) -> list[dict[str, Any]]:
        entities = self.ner_pipeline(text)
        cleaned_entities: list[dict[str, Any]] = []

        for entity in entities:
            entity_text = entity.get("word", "")
            entity_label = entity.get("entity_group") or entity.get("entity") or ""
            confidence = round(float(entity.get("score", 0.0)), 4)

            cleaned_entities.append(
                {
                    "entity": entity_text.replace(" ##", "").replace("##", "").strip(),
                    "label": entity_label,
                    "confidence": confidence,
                }
            )

        return cleaned_entities
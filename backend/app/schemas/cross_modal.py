"""Schemas for cross-modal (article + image) verification.

The ``*LLM`` models are what the vision model must return. They follow the text module's
``LLMModel`` conventions (no defaults, enums as Literals, range checks in validators) so the same
schema works with Gemini and OpenAI structured outputs. Everything else is built by our code.
"""

from __future__ import annotations

import re
from typing import Dict, List, Literal

from pydantic import field_validator, model_validator

from fake_news_verification.src.schemas import LLMModel

                                                                               
                      
                                                                               
ImageClaimRelation = Literal["SUPPORTS", "PARTIALLY_SUPPORTS", "CONTRADICTS", "NOT_SHOWN", "CANNOT_DETERMINE"]
RelationshipVerdict = Literal["MATCH", "PARTIAL_MATCH", "MISMATCH", "INSUFFICIENT_EVIDENCE", "AMBIGUOUS"]
ArticleFactuality = Literal["TRUE", "MOSTLY_TRUE", "MIXED", "MOSTLY_FALSE", "FALSE", "UNVERIFIABLE"]
ImageAuthenticity = Literal["LIKELY_REAL", "LIKELY_MANIPULATED", "INCONCLUSIVE"]

RELATION_LABELS: Dict[str, str] = {
    "SUPPORTS": "Supports",
    "PARTIALLY_SUPPORTS": "Partially supports",
    "CONTRADICTS": "Contradicts",
    "NOT_SHOWN": "Does not show this",
    "CANNOT_DETERMINE": "Cannot be determined",
}
RELATIONSHIP_LABELS: Dict[str, str] = {
    "MATCH": "Match",
    "PARTIAL_MATCH": "Partial match",
    "MISMATCH": "Mismatch",
    "INSUFFICIENT_EVIDENCE": "Insufficient evidence",
    "AMBIGUOUS": "Ambiguous",
}
RELATIONSHIP_MEANINGS: Dict[str, str] = {
    "MATCH": "The visual contents are consistent with the relevant article descriptions.",
    "PARTIAL_MATCH": "Some aspects match, but important details remain unsupported or inconsistent.",
    "MISMATCH": "The image depicts something materially unrelated to the article or contradicts its central visual description.",
    "INSUFFICIENT_EVIDENCE": "The image does not contain enough information to establish whether it is related to the article.",
    "AMBIGUOUS": "The available evidence supports more than one reasonable interpretation.",
}
FACTUALITY_LABELS: Dict[str, str] = {
    "TRUE": "True", "MOSTLY_TRUE": "Mostly true", "MIXED": "Mixed", "MOSTLY_FALSE": "Mostly false",
    "FALSE": "False", "UNVERIFIABLE": "Unverifiable",
}
AUTHENTICITY_LABELS: Dict[str, str] = {
    "LIKELY_REAL": "Likely real", "LIKELY_MANIPULATED": "Likely manipulated", "INCONCLUSIVE": "Inconclusive",
}

Certainty = Literal["clear", "likely", "uncertain"]
VisualCategory = Literal[
    "person", "group_of_people", "object", "vehicle", "building_or_landmark", "natural_feature", "animal",
    "text", "sign_or_logo", "activity", "event_or_incident", "scene", "other",
]
_ELEMENT_ID = re.compile(r"V\d{1,3}")


                                                                               
                                                            
                                                                               
class VisualElementLLM(LLMModel):
    element_id: str
    category: VisualCategory
    description: str
    location_in_image: str
    certainty: Certainty

    @field_validator("element_id")
    @classmethod
    def _id(cls, v: str) -> str:
        if not _ELEMENT_ID.fullmatch(v):
            raise ValueError("element_id must look like 'V1', 'V2', ...")
        return v

    @field_validator("description")
    @classmethod
    def _desc(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("description must not be empty")
        return v


class VisibleTextLLM(LLMModel):
    text: str
    context: str
    legibility: Literal["clear", "partial", "unclear"]


class IdentifiedEntityLLM(LLMModel):
    name: str
    entity_type: Literal["person", "landmark", "vehicle", "organization_or_logo", "place", "other"]
    basis: str
    certainty: Certainty

    @field_validator("basis")
    @classmethod
    def _basis(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("every identification needs the visible basis for it")
        return v


class ImageUnderstandingLLM(LLMModel):
    summary: str
    image_type: Literal["photograph", "screenshot", "illustration_or_drawing", "chart_or_diagram",
                        "composite_or_collage", "document", "other", "unclear"]
    main_subjects: List[str]
    objects: List[str]
    activities: List[str]
    scene: str
    setting: Literal["indoor", "outdoor", "mixed", "unclear"]
    people_description: str
    elements: List[VisualElementLLM]
    visible_text: List[VisibleTextLLM]
    identified_entities: List[IdentifiedEntityLLM]
    visible_dates_or_times: List[str]
    location_clues: List[str]
    cannot_establish: List[str]
    quality_notes: str

    @field_validator("summary", "scene")
    @classmethod
    def _required(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v

    @model_validator(mode="after")
    def _elements(self):
        ids = [e.element_id for e in self.elements]
        if not ids:
            raise ValueError("list at least one visual element (V1, V2, ...)")
        if len(ids) != len(set(ids)):
            raise ValueError("element_id values must be unique")
        if len(ids) > 30:
            raise ValueError("list at most 30 visual elements")
        return self


                                                                               
                                                                         
                                                                               
class ClaimImageComparisonLLM(LLMModel):
    claim_id: str
    visually_assessable: bool
    relation: ImageClaimRelation
    visual_evidence_ids: List[str]
    visual_evidence: str
    unestablished_aspects: List[str]
    explanation: str

    @field_validator("explanation", "visual_evidence")
    @classmethod
    def _text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v


class ContradictingElementLLM(LLMModel):
    element_id: str
    explanation: str


class CrossModalComparisonLLM(LLMModel):
    article_subject: str
    topic_relation: Literal["same_subject", "related_subject", "unrelated_subject", "unclear"]
    topic_relation_confidence: Literal["high", "medium", "low"]
    topic_relation_explanation: str
    depicts_reported_event: Literal["consistent_with_event", "not_the_event", "cannot_tell"]
    contradicting_elements: List[ContradictingElementLLM]
    comparisons: List[ClaimImageComparisonLLM]
    alternative_interpretations: List[str]
    suggested_verdict: RelationshipVerdict
    explanation: str

    @field_validator("explanation", "topic_relation_explanation")
    @classmethod
    def _text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v

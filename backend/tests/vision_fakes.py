"""Scripted vision model for cross-modal tests. Each scenario fixes what the 'model' reports seeing and how it
compares claims; the system's validation and decision rules are what the tests exercise. No network, no keys."""

from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Optional

from fake_news_verification.src.llm_providers import LLMProvider

from app.schemas.cross_modal import CrossModalComparisonLLM, ImageUnderstandingLLM


def element(i: int, category: str, description: str, certainty: str = "clear") -> dict:
    return {"element_id": f"V{i}", "category": category, "description": description,
            "location_in_image": "centre", "certainty": certainty}


def description(summary: str, elements: List[dict], subjects: List[str], scene: str, *, text: Optional[List[dict]] = None,
                entities: Optional[List[dict]] = None) -> dict:
    return {
        "summary": summary, "image_type": "photograph", "main_subjects": subjects, "objects": [], "activities": [],
        "scene": scene, "setting": "outdoor", "people_description": "No individual is identifiable.",
        "elements": elements, "visible_text": text or [], "identified_entities": entities or [],
        "visible_dates_or_times": [], "location_clues": [],
        "cannot_establish": ["exact location", "date of capture"], "quality_notes": "Sharp, no visible editing.",
    }


def comparison(cid: str, assessable: bool, relation: str, ids: List[str], unestablished: Optional[List[str]] = None) -> dict:
    return {"claim_id": cid, "visually_assessable": assessable, "relation": relation, "visual_evidence_ids": ids,
            "visual_evidence": "Nothing in the image addresses this claim." if not ids else f"Elements {', '.join(ids)}.",
            "unestablished_aspects": unestablished or [], "explanation": f"{relation} for {cid}."}


def cross(comps: List[dict], *, topic: str, confidence: str = "high", event: str = "cannot_tell", suggested: str,
          interpretations: Optional[List[str]] = None, contradicting: Optional[List[dict]] = None) -> dict:
    return {"article_subject": "Scripted subject.", "topic_relation": topic, "topic_relation_confidence": confidence,
            "topic_relation_explanation": "Scripted topic explanation.", "depicts_reported_event": event,
            "contradicting_elements": contradicting or [], "comparisons": comps,
            "alternative_interpretations": interpretations or [], "suggested_verdict": suggested,
            "explanation": "Scripted overall explanation."}


class FakeVisionLLM(LLMProvider):
    """``responses[ImageUnderstandingLLM]`` / ``responses[CrossModalComparisonLLM]``: a dict, a callable
    ``(prompt) -> dict``, or a list consumed in order (to test validation feedback)."""

    name = "fake-vision"

    def __init__(self, understanding, comparison_fn):
        super().__init__("fake-vision-model", sleep=lambda _s: None)
        self.responses = {ImageUnderstandingLLM: understanding, CrossModalComparisonLLM: comparison_fn}
        self.calls: List[Dict[str, str]] = []
        self._pos: Dict[str, int] = {}

    def _generate_raw(self, system_prompt, prompt, schema):
        self.calls.append({"schema": schema.__name__, "prompt": prompt, "system": system_prompt})
        entry = self.responses[schema]
        if isinstance(entry, list):
            i = self._pos.get(schema.__name__, 0)
            self._pos[schema.__name__] = i + 1
            entry = entry[min(i, len(entry) - 1)]
        if callable(entry):
            entry = entry(prompt)
        return json.dumps(entry)


def claim_ids_in(prompt: str) -> List[str]:
    return re.findall(r"claim_id: (C\d+)", prompt)


                                                                             
                                                                                      
                                                                                              
                                                                                                              
def _rest(ids_done, prompt):
    return [comparison(c, False, "NOT_SHOWN", []) for c in claim_ids_in(prompt) if c not in ids_done]


SCENARIOS: Dict[str, Callable[[], tuple]] = {}


def scenario(name):
    def deco(fn):
        SCENARIOS[name] = fn
        return fn
    return deco


@scenario("unrelated")                                                                
def _unrelated():
    d = description("A crowded cricket stadium during a match.",
                    [element(1, "scene", "Cricket stadium with floodlights"), element(2, "group_of_people", "Crowd in stands"),
                     element(3, "activity", "Players on a cricket pitch")], ["cricket stadium", "crowd"], "A stadium at night.")
    return d, lambda p: cross([comparison("C1", True, "NOT_SHOWN", []), comparison("C2", True, "NOT_SHOWN", [])]
                               + _rest({"C1", "C2"}, p), topic="unrelated_subject", suggested="MISMATCH")


@scenario("related")                                         
def _related():
    d = description("A rocket lifting off from a coastal launch pad with a large exhaust plume.",
                    [element(1, "vehicle", "Rocket lifting off"), element(2, "event_or_incident", "Exhaust plume and flames"),
                     element(3, "building_or_landmark", "Launch tower")], ["rocket launch"], "A coastal launch site.")
    return d, lambda p: cross([comparison("C1", True, "SUPPORTS", ["V1", "V2"])] + _rest({"C1"}, p),
                              topic="same_subject", event="consistent_with_event", suggested="MATCH")


@scenario("partial")                                                                                             
def _partial():
    d, _ = _related()
    return d, lambda p: cross([comparison("C1", True, "SUPPORTS", ["V1"], ["the date 15 August 2026", "that it is India's launch"])]
                              + _rest({"C1"}, p), topic="same_subject", event="consistent_with_event", suggested="MATCH")


@scenario("not_visual")                                                                                         
def _not_visual():
    d = description("A portrait of a person in a laboratory coat in front of a whiteboard.",
                    [element(1, "person", "Person in a lab coat"), element(2, "object", "Whiteboard with diagrams")],
                    ["person", "laboratory"], "An indoor laboratory.")
    return d, lambda p: cross([comparison(c, False, "NOT_SHOWN", []) for c in claim_ids_in(p)],
                              topic="related_subject", confidence="medium", suggested="MISMATCH")


@scenario("ambiguous")                                                                                       
def _ambiguous():
    d = description("A bright streak of light in a night sky above a city skyline.",
                    [element(1, "event_or_incident", "Bright streak of light in the sky", "uncertain"),
                     element(2, "scene", "City skyline at night")], ["light in the sky"], "Night sky over a city.")
    return d, lambda p: cross([comparison("C1", True, "CANNOT_DETERMINE", [])] + _rest({"C1"}, p), topic="unclear",
                              confidence="low", suggested="AMBIGUOUS",
                              interpretations=["A rocket launch seen from a distance", "Fireworks or a meteor"])


@scenario("contradicted")                                                                                 
def _contradicted():
    d = description("A rocket on a launch pad under a banner reading 'Test flight March 2019'.",
                    [element(1, "vehicle", "Rocket on a launch pad"),
                     element(2, "text", "Banner reading 'Test flight March 2019'")], ["rocket"], "A launch site.",
                    text=[{"text": "Test flight March 2019", "context": "banner", "legibility": "clear"}])
    return d, lambda p: cross([comparison("C1", True, "CONTRADICTS", ["V2"])] + _rest({"C1"}, p), topic="same_subject",
                              event="not_the_event", suggested="MISMATCH",
                              contradicting=[{"element_id": "V2", "explanation": "The banner names a 2019 test flight."}])

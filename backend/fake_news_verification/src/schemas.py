"""Typed data structures shared by every stage of the verification pipeline.

Two families of models live here:

* **LLM-facing models** (``*LLM``-style names and the extraction / query /
  evidence-assessment schemas).  These are the schemas the language models must
  return.  They deliberately avoid free-form dictionaries, defaults and numeric
  constraints so the same schema works with both Gemini and OpenAI structured
  outputs.  Range checks are done in Pydantic validators instead.
* **Internal models** (``SourceRecord``, ``EvidenceItem``, ``ClaimVerification``,
  ``AnalysisResult`` ...).  These are created by *our code*, never by a model.
  In particular, an LLM can never create a source record: it can only refer to
  source / evidence identifiers that our code issued.
"""

from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


                                                                               
          
                                                                               
class Verdict(str, Enum):
    """The nine claim-level verdict categories."""

    SUPPORTED = "SUPPORTED"
    MOSTLY_SUPPORTED = "MOSTLY_SUPPORTED"
    PARTIALLY_TRUE = "PARTIALLY_TRUE"
    MISLEADING = "MISLEADING"
    CONTRADICTED = "CONTRADICTED"
    OUTDATED = "OUTDATED"
    DISPUTED = "DISPUTED"
    UNVERIFIABLE = "UNVERIFIABLE"
    OPINION_PREDICTION = "OPINION_PREDICTION"


VERDICT_ORDER: List[Verdict] = list(Verdict)

VERDICT_LABELS: Dict[Verdict, str] = {
    Verdict.SUPPORTED: "SUPPORTED",
    Verdict.MOSTLY_SUPPORTED: "MOSTLY SUPPORTED",
    Verdict.PARTIALLY_TRUE: "PARTIALLY TRUE",
    Verdict.MISLEADING: "MISLEADING",
    Verdict.CONTRADICTED: "CONTRADICTED",
    Verdict.OUTDATED: "OUTDATED",
    Verdict.DISPUTED: "DISPUTED",
    Verdict.UNVERIFIABLE: "UNVERIFIABLE",
    Verdict.OPINION_PREDICTION: "OPINION / PREDICTION",
}

                                                                                
VERDICT_COLORS: Dict[Verdict, str] = {
    Verdict.SUPPORTED: "#1b8a3a",                 
    Verdict.MOSTLY_SUPPORTED: "#6aa84f",                
    Verdict.PARTIALLY_TRUE: "#c98a00",            
    Verdict.MISLEADING: "#d9661f",                 
    Verdict.CONTRADICTED: "#c62828",            
    Verdict.OUTDATED: "#4a6fa5",                      
    Verdict.DISPUTED: "#7b3fa0",                   
    Verdict.UNVERIFIABLE: "#6b6b6b",             
    Verdict.OPINION_PREDICTION: "#1f6fd0",       
}

VERDICT_SYMBOLS: Dict[Verdict, str] = {
    Verdict.SUPPORTED: "✔",
    Verdict.MOSTLY_SUPPORTED: "✔",
    Verdict.PARTIALLY_TRUE: "◐",
    Verdict.MISLEADING: "⚠",
    Verdict.CONTRADICTED: "✘",
    Verdict.OUTDATED: "◷",
    Verdict.DISPUTED: "⇄",
    Verdict.UNVERIFIABLE: "?",
    Verdict.OPINION_PREDICTION: "✎",
}

ConfidenceLevel = Literal["High", "Moderate", "Low"]


def confidence_level(score: Optional[int]) -> Optional[ConfidenceLevel]:
    """Map a 0-100 score to the fixed confidence bands (80+ / 60-79 / 0-59)."""
    if score is None:
        return None
    if score >= 80:
        return "High"
    if score >= 60:
        return "Moderate"
    return "Low"


                                                                               
              
                                                                               
class LLMModel(BaseModel):
    """Base for schemas that a language model must produce."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


def _dedupe_strings(values: List[str]) -> List[str]:
    seen, out = set(), []
    for v in values:
        v = (v or "").strip()
        if v and v.lower() not in seen:
            seen.add(v.lower())
            out.append(v)
    return out


                                                                               
                  
                                                                               
ClaimType = Literal["factual", "opinion", "prediction", "speculation"]
ClaimCategory = Literal[
    "event",
    "date_or_time",
    "location",
    "person_or_organization",
    "government_decision",
    "scientific_finding",
    "statistic",
    "financial",
    "political_statement",
    "historical",
    "technology",
    "public_announcement",
    "other",
]


class ExtractedClaim(LLMModel):
    claim_id: str
    original_text: str
    normalized_claim: str
    claim_type: ClaimType
    category: ClaimCategory
    entities: List[str]
    dates: List[str]
    numbers: List[str]
    regions: List[str]
    attribution: Optional[str]
    qualifiers: List[str]
    context: str

    @field_validator("claim_id")
    @classmethod
    def _claim_id_format(cls, v: str) -> str:
        import re

        if not re.fullmatch(r"C\d{1,3}", v):
            raise ValueError("claim_id must look like 'C1', 'C2', ...")
        return v

    @field_validator("original_text", "normalized_claim")
    @classmethod
    def _not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("must not be empty")
        return v

    @field_validator("entities", "dates", "numbers", "regions", "qualifiers")
    @classmethod
    def _clean_lists(cls, v: List[str]) -> List[str]:
        return _dedupe_strings(v)

    @property
    def is_factual(self) -> bool:
        return self.claim_type == "factual"


class ClaimExtractionResult(LLMModel):
    article_summary: str
    claims: List[ExtractedClaim]

    @field_validator("article_summary")
    @classmethod
    def _summary_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("article_summary must not be empty")
        return v

    @model_validator(mode="after")
    def _unique_ids(self):
        ids = [c.claim_id for c in self.claims]
        if len(ids) != len(set(ids)):
            raise ValueError("claim_id values must be unique")
        return self


                                                                               
                  
                                                                               
QueryPurpose = Literal["verify", "challenge", "primary_source"]


class SearchQuery(LLMModel):
    query: str
    purpose: QueryPurpose
    rationale: str

    @field_validator("query")
    @classmethod
    def _query_ok(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v) < 5:
            raise ValueError("query is too short to be useful")
        if len(v) > 300:
            raise ValueError("query is longer than 300 characters")
        return v


class ClaimQueries(LLMModel):
    claim_id: str
    queries: List[SearchQuery]


class QueryGenerationResult(LLMModel):
    items: List[ClaimQueries]


                                                                               
                      
                                                                               
SourceCategory = Literal[
    "primary",                 
    "institutional",           
    "journalism",              
    "fact_check",              
    "supplementary",           
    "unclassified",                                                            
]

SOURCE_LEVELS: Dict[str, int] = {
    "primary": 1,
    "institutional": 2,
    "journalism": 3,
    "fact_check": 4,
    "supplementary": 5,
    "unclassified": 5,
}

SOURCE_CATEGORY_LABELS: Dict[str, str] = {
    "primary": "Level 1 - Primary source",
    "institutional": "Level 2 - Established institution",
    "journalism": "Level 3 - Reputable journalism",
    "fact_check": "Level 4 - Independent fact-checker",
    "supplementary": "Level 5 - Supplementary source",
    "unclassified": "Unclassified domain (treated as Level 5)",
}

ContentStatus = Literal["full_text", "snippet_only"]


class SourceRecord(BaseModel):
    """A web source that was actually returned by the search provider."""

    source_id: str
    url: str
    title: str
    publisher: str
    domain: str
    publication_date: Optional[str] = None
    retrieval_date: str
    source_category: SourceCategory
    category_basis: str = ""
    search_score: Optional[float] = None
    snippet: str = ""
    content: str = ""                                                           
    content_status: ContentStatus = "snippet_only"
    extraction_error: Optional[str] = None
    found_for_claims: List[str] = Field(default_factory=list)
    found_by_queries: List[str] = Field(default_factory=list)
    injection_suspected: bool = False

    @property
    def retrieved_text(self) -> str:
        """Best available text for excerpt validation."""
        return self.content or self.snippet


EvidenceRelationship = Literal[
    "supports", "contradicts", "provides_context", "neutral_or_inconclusive"
]
Relevance = Literal["high", "medium", "low", "none"]
Directness = Literal["direct", "indirect"]
EvidenceType = Literal["primary", "secondary", "unclear"]


class EvidenceAssessmentItem(LLMModel):
    source_id: str
    relationship: EvidenceRelationship
    relevance: Relevance
    directness: Directness
    evidence_type: EvidenceType
    excerpt: str
    relevance_explanation: str
    confirms: Optional[str]
    contradicts: Optional[str]
    missing_context: Optional[str]
    discrepancies: List[str]
    republishes_source_id: Optional[str]


class ClaimEvidenceAssessment(LLMModel):
    claim_id: str
    items: List[EvidenceAssessmentItem]


class EvidenceItem(BaseModel):
    """Evidence linking one claim to one retrieved source (built by our code)."""

    evidence_id: str
    claim_id: str
    source_id: str
    source_title: str
    publisher: str
    url: str
    domain: str
    publication_date: Optional[str] = None
    retrieval_date: str
    source_category: SourceCategory                                    
    effective_category: SourceCategory                                        
    excerpt: str
    evidence_relationship: EvidenceRelationship
    relevance: Relevance
    directness: Directness
    evidence_type: EvidenceType
    relevance_explanation: str
    confirms: Optional[str] = None
    contradicts: Optional[str] = None
    missing_context: Optional[str] = None
    discrepancies: List[str] = Field(default_factory=list)
    content_status: ContentStatus = "snippet_only"
    independence_group: str = ""
    injection_suspected: bool = False

    @property
    def is_usable(self) -> bool:
        return self.relevance != "none" and bool(self.excerpt.strip())


                                                                               
              
                                                                               
class VerificationLLMOutput(LLMModel):
    claim_id: str
    verdict: Verdict
    confidence_score: int
    confidence_explanation: str
    short_explanation: str
    supporting_evidence_ids: List[str]
    contradicting_evidence_ids: List[str]
    context_evidence_ids: List[str]
    missing_information: List[str]
    final_reasoning: str
    why_not_other_verdicts: str
    timeline_notes: Optional[str]

    @field_validator("confidence_score")
    @classmethod
    def _score_range(cls, v: int) -> int:
        if not 0 <= v <= 100:
            raise ValueError("confidence_score must be between 0 and 100")
        return v

    @field_validator(
        "confidence_explanation", "short_explanation", "final_reasoning", "why_not_other_verdicts"
    )
    @classmethod
    def _required_text(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("explanation fields must not be empty")
        return v


class ClaimVerification(BaseModel):
    """Final verification result for one claim (after code-level checks)."""

    claim_id: str
    verdict: Verdict
    confidence_score: Optional[int] = None
    confidence_level: Optional[ConfidenceLevel] = None
    confidence_explanation: str = ""
    short_explanation: str = ""
    supporting_evidence_ids: List[str] = Field(default_factory=list)
    contradicting_evidence_ids: List[str] = Field(default_factory=list)
    context_evidence_ids: List[str] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)
    final_reasoning: str = ""
    why_not_other_verdicts: str = ""
    timeline_notes: Optional[str] = None
    independent_source_count: int = 0
    policy_notes: List[str] = Field(default_factory=list)
    generated_by: Literal["llm", "system"] = "llm"


class ClaimAnalysis(BaseModel):
    claim: ExtractedClaim
    status: Literal["verified", "not_applicable", "error"]
    queries: List[SearchQuery] = Field(default_factory=list)
    source_ids: List[str] = Field(default_factory=list)
    evidence: List[EvidenceItem] = Field(default_factory=list)
    verification: Optional[ClaimVerification] = None
    limitations: List[str] = Field(default_factory=list)
    error: Optional[str] = None


                                                                               
                                            
                                                                               
class OverallAssessmentLLM(LLMModel):
    headline: str
    summary: str
    key_findings: List[str]
    reader_guidance: str

    @field_validator("headline", "summary", "reader_guidance")
    @classmethod
    def _nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be empty")
        return v


class OverallAssessment(BaseModel):
    headline: str
    summary: str
    key_findings: List[str] = Field(default_factory=list)
    reader_guidance: str = ""
    verdict_profile: str = ""
    generated_by: Literal["llm", "system"] = "llm"


class ResearchMetadata(BaseModel):
    search_provider: str = ""
    llm_provider: str = ""
    llm_model: str = ""
    analysis_timestamp: str = ""
    duration_seconds: Optional[float] = None
    claims_analyzed: int = 0
    searches_performed: int = 0
    extract_calls: int = 0
    llm_calls: int = 0
    unique_search_results_seen: int = 0
    unique_sources_retrieved: int = 0
    usable_evidence_items: int = 0
    search_failures: int = 0
    extraction_failures: int = 0
    rejected_excerpts: int = 0


class AnalysisResult(BaseModel):
    status: Literal["completed", "completed_with_limitations", "failed"]
    failed_stage: Optional[str] = None
    errors: List[str] = Field(default_factory=list)
    input_warnings: List[str] = Field(default_factory=list)
    article_text: str = ""
    article_summary: str = ""
    claims: List[ExtractedClaim] = Field(default_factory=list)
    claim_analyses: List[ClaimAnalysis] = Field(default_factory=list)
    sources: List[SourceRecord] = Field(default_factory=list)
    overall: Optional[OverallAssessment] = None
    limitations: List[str] = Field(default_factory=list)
    metadata: ResearchMetadata = Field(default_factory=ResearchMetadata)
    debug_log: List[str] = Field(default_factory=list)

                                                                              
    def source_by_id(self, source_id: str) -> Optional[SourceRecord]:
        for s in self.sources:
            if s.source_id == source_id:
                return s
        return None

    def verdict_counts(self) -> Dict[Verdict, int]:
        counts = {v: 0 for v in VERDICT_ORDER}
        for a in self.claim_analyses:
            if a.verification is not None:
                counts[a.verification.verdict] += 1
        return counts

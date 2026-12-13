from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator, model_validator


class ScoutRequest(BaseModel):
    role: str | None = Field(default=None, max_length=300, description="Role or job title to research")
    location: str | None = Field(default=None, max_length=200, description="City, region, or country")
    country_code: str | None = Field(default=None, min_length=2, max_length=2)
    seniority: str | None = Field(default=None, max_length=80)
    work_mode: Literal["onsite", "hybrid", "remote", "any"] | None = None
    currency: str | None = Field(default=None, max_length=8)
    extra_details: str | None = Field(default=None, max_length=4000)
    include_himalayas: bool = True

    @field_validator("country_code")
    @classmethod
    def normalize_country_code(cls, value: str | None) -> str | None:
        normalized = value.strip().upper() if value else None
        if normalized and not normalized.isalpha():
            raise ValueError("country_code must contain letters only")
        return normalized


class SearchPlan(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    role: str | None = None
    location: str | None = None
    country_code: str | None = None
    seniority: str | None = None
    work_mode: str | None = None
    currency: str | None = None
    extra_details: str | None = None
    include_himalayas: bool = True
    sources: list[str] = Field(default_factory=list)
    source_warnings: list[str] = Field(default_factory=list)
    broaden_if_sparse: bool = True
    max_broadening_attempts: int = 2


class ResumeRequest(BaseModel):
    answers: str | None = Field(default=None, min_length=1, max_length=4000)
    decision: Literal["approve", "edit"] | None = None
    edited_query: str | None = Field(default=None, min_length=1, max_length=2000)
    edited_plan: SearchPlan | None = None

    @model_validator(mode="after")
    def validate_resume_action(self):
        if self.answers is None and self.decision is None:
            raise ValueError("Provide answers for clarification or a plan decision.")
        if self.answers is not None and self.decision is not None:
            raise ValueError("Use either answers or a plan decision, not both.")
        if self.decision == "edit" and not (self.edited_query or self.edited_plan):
            raise ValueError("Provide edited_query or edited_plan when decision is 'edit'.")
        if self.decision == "edit" and self.edited_query and self.edited_plan:
            raise ValueError("Provide either edited_query or edited_plan, not both.")
        if self.decision == "approve" and (self.edited_query or self.edited_plan):
            raise ValueError("Plan edits are only accepted when decision is 'edit'.")
        return self


class Posting(BaseModel):
    posting_id: str
    source: str
    title: str
    company: str | None = None
    location: str | None = None
    description: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: str | None = None
    created_at: str | None = None
    employment_type: str | None = None
    url: HttpUrl | None = None
    skills: list[str] = Field(default_factory=list)


class EvidenceInsight(BaseModel):
    dimension: Literal["demand_volume", "compensation", "skills"]
    finding: str
    evidence_posting_ids: list[str] = Field(default_factory=list)
    confidence: Literal["High", "Medium", "Low"]

    @field_validator("evidence_posting_ids", mode="before")
    @classmethod
    def normalize_evidence_ids(cls, value: object) -> object:
        # Some providers serialize numeric-looking posting IDs as JSON numbers.
        if isinstance(value, list):
            return [
                str(item) if isinstance(item, (str, int)) and not isinstance(item, bool) else item
                for item in value
            ]
        return value


class BatchAnalysis(BaseModel):
    demand_and_volume: str
    compensation: str
    skills: list[str] = Field(default_factory=list)
    skill_counts: list["SkillCount"] = Field(default_factory=list)
    insights: list[EvidenceInsight] = Field(default_factory=list)


class SkillCount(BaseModel):
    skill: str
    count: int = Field(ge=0)


class MarketBrief(BaseModel):
    summary: str
    insights: list[EvidenceInsight]
    recommendations: list[str]
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"] | None
    hiring_outlook_reason: str
    assumptions: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    clarification_answers: list[str] = Field(default_factory=list)
    source_notes: list[str] = Field(default_factory=list)


class ScoutResponse(BaseModel):
    thread_id: str
    status: Literal["needs_clarification", "needs_approval", "completed", "blocked", "failed"]
    questions: list[str] = Field(default_factory=list)
    search_plan: SearchPlan | None = None
    remembered_preferences: dict[str, str] = Field(default_factory=dict)
    brief: MarketBrief | None = None
    markdown: str | None = None
    evidence_sources: list["PostingEvidence"] = Field(default_factory=list)
    postings_analyzed: int = 0
    sources: list[str] = Field(default_factory=list)
    token_estimate: int = 0
    query_compressed: bool = False
    error: str | None = None


class PostingEvidence(BaseModel):
    posting_id: str
    source: str
    title: str
    company: str | None = None
    location: str | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: str | None = None
    url: HttpUrl | None = None


ScoutResponse.model_rebuild()
BatchAnalysis.model_rebuild()


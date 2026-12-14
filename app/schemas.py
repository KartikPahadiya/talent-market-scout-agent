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


class RunNotes(BaseModel):
    clarification_questions: list[str] = Field(
        default_factory=list,
        description="Clarification questions asked before searching.",
    )
    clarification_answers: list[str] = Field(
        default_factory=list,
        description="User answers received for clarification questions.",
    )
    postings_analyzed: int = Field(
        default=0,
        ge=0,
        description="Relevant, locally scoped postings used to compute market metrics.",
    )
    token_estimate: int = Field(default=0, ge=0, description="Estimated tokens in the query sent to job sources after optional compression.")
    query_token_estimate_before: int = Field(default=0, ge=0, description="Estimated query tokens before compression.")
    query_token_limit: int = Field(default=1200, ge=1, description="Configured query-token limit that triggers compression.")
    query_compressed: bool = Field(default=False, description="Whether the query compression step ran for this search.")
    assumptions: list[str] = Field(
        default_factory=list,
        description="Scope, normalization, data-quality, and confidence assumptions for this run.",
    )


class MarketBrief(BaseModel):
    summary: str = Field(description="Two or three sentences summarizing this role and location's market evidence.")
    insights: list[EvidenceInsight] = Field(
        description="Evidence-backed demand, compensation, and skills findings with confidence and posting IDs."
    )
    recommendations: list[str] = Field(
        description="Suggested job title, evidence-aware salary guidance, and top skills for the job description."
    )
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"] | None = Field(
        description="One outlook category when evidence is sufficient; null when the result set cannot support an assessment."
    )
    hiring_outlook_reason: str = Field(description="One-line reason for the hiring outlook or why it is unassessed.")
    assumptions: list[str] = Field(default_factory=list, description="Run assumptions; repeated in run_notes for clarity.")
    clarification_questions: list[str] = Field(default_factory=list, description="Questions asked during this run; repeated in run_notes.")
    clarification_answers: list[str] = Field(default_factory=list, description="Answers received during this run; repeated in run_notes.")
    source_notes: list[str] = Field(default_factory=list, description="Sources queried, scope limitations, and source errors.")
    run_notes: RunNotes = Field(
        default_factory=RunNotes,
        description="Questions, answers, analyzed posting count, and assumptions for this run.",
    )


class ScoutResponse(BaseModel):
    thread_id: str
    status: Literal["needs_clarification", "needs_approval", "completed", "blocked", "failed"]
    questions: list[str] = Field(default_factory=list)
    search_plan: SearchPlan | None = None
    remembered_preferences: dict[str, str] = Field(default_factory=dict)
    brief: MarketBrief | None = Field(default=None, description="Structured JSON market brief and run notes.")
    markdown: str | None = Field(default=None, description="Readable Markdown version of the same market brief.")
    evidence_sources: list["PostingEvidence"] = Field(default_factory=list)
    postings_analyzed: int = Field(
        default=0,
        ge=0,
        description="Relevant, locally scoped postings used for market metrics; also listed in brief.run_notes.",
    )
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


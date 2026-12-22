from typing import Literal
from .assessment import Assessment, Check, Status
from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["Passport", "Visa", "Aadhaar", "Unknown"]
Disposition = Literal["Clear", "Escalate", "Needs review"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="allow")


class Login(BaseModel):
    username: str = Field(max_length=80)
    password: str = Field(max_length=256)


class Actor(BaseModel):
    username: str
    role: str


class Revision(BaseModel):
    version: int = Field(ge=1)


class SelectSample(Revision):
    sample_id: str = Field(max_length=80)


class Correction(Revision):
    type: Kind | None = None
    field: str | None = None
    value: str | None = Field(default=None, max_length=80)


class Note(Revision):
    reason: str = Field(min_length=3, max_length=400)


class Decision(Note):
    disposition: Disposition


class Sample(Contract):
    id: str
    title: str
    type: str


class FieldEvidence(Contract):
    value: str
    normalized: str
    confidence: float
    source: str
    region: list[int] | None = None
    review_state: str
    reviewer_value: str | None = None


class Finding(Contract):
    rule_id: str
    version: str
    outcome: Literal["pass", "fail", "uncertain", "unavailable", "not applicable"]
    severity: str
    source: str
    explanation: str
    action: str
    group: str
    points: int
    field: str | None = None
    region: list[int] | None = None
    document_ids: list[str] | None = None


class Score(Contract):
    version: str
    total: int
    baseline: int
    level: str | None
    status: str
    coverage: int
    contributions: dict[str, int]
    overrides: list[str]


class Attempt(BaseModel):
    at: str
    state: str
    detail: str


class Document(Contract):
    id: str
    type: Kind
    fields: dict[str, FieldEvidence]
    findings: list[Finding]
    score: Score
    width: int
    height: int
    has_preview: bool
    version: int
    attempts: list[Attempt]


class Event(BaseModel):
    at: str
    actor: str
    action: str
    version: int


class SavedDecision(Decision):
    at: str
    actor: str


class Summary(BaseModel):
    checked_at: str | None = None
    masked_reference: str | None = None
    kind: str | None = None
    verdict: str | None = None
    auto_decision: str | None = None
    attempts: int = 0
    findings_count: int = 0
    primary_discard_reason: str | None = None
    duration_ms: int | None = None
    rescan_resolved: bool = False
    basis: str | None = None
    id: str
    version: int
    created_at: str
    status: str


class Screening(BaseModel):
    id: str
    kind: Literal["pan", "aadhaar"]
    at: str
    actor: str
    version: int
    retry: str | None = None
    assessment: Assessment


class VerificationJob(BaseModel):
    case_id: str
    id: str
    actor: str
    version: int
    kind: Literal["aadhaar", "pan"]
    retry: str | None
    at: str
    state: Literal["running", "completed", "failed", "cancelled", "conflict"]
    stage: int = Field(ge=1, le=13)
    outcomes: dict[str, Status] = Field(default_factory=dict)
    checks: list[Check] = Field(default_factory=list)


class SavedNote(BaseModel):
    actor: str
    at: str
    text: str


class Case(Summary):
    clearance_blocked: bool = False
    screenings: list[Screening] = []
    jobs: list[VerificationJob] = []
    notes: list[SavedNote] = []
    documents: list[Document]
    findings: list[Finding]
    score: Score
    decisions: list[SavedDecision]
    events: list[Event]

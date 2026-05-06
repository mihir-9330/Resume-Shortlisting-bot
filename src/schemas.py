from typing import List, Literal
from pydantic import BaseModel

class IntentClassification(BaseModel):
    intent: Literal['shortlist', 'summary', 'help']
    confidence: float
    reason: str

class DecisionOutput(BaseModel):
    action: Literal['retrieve', 'tool', 'direct']
    reason: str

class ToolInput(BaseModel):
    job_description: str
    candidates: List[str]
    top_k: int = 3

class CandidateScore(BaseModel):
    resume_id: str
    name: str
    score: float
    match_summary: str

class ToolOutput(BaseModel):
    ranked_candidates: List[CandidateScore]
    source: str

class FinalResponse(BaseModel):
    intent: str
    decision: DecisionOutput
    result: ToolOutput
    trace: List[str]

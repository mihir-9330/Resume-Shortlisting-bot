import os
from typing import List
from pydantic import ValidationError
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAI
from src.schemas import IntentClassification, DecisionOutput, FinalResponse, ToolInput, ToolOutput, CandidateScore
from src.tools import rank_resumes


class ResumeAgent:
    """Orchestrates intent routing, retrieval, and response construction."""

    def __init__(self, model_name: str = 'gemini-3.1-pro-preview', embedding_model_name: str = 'gemini-embedding-2'):
        self.model_name = model_name
        self.embedding_model_name = embedding_model_name
        self.llm = GoogleGenerativeAI(model=self.model_name)
        self.trace: List[str] = []

    def classify_intent(self, query: str) -> IntentClassification:
        lower = query.lower()
        self.trace.append(f'Classifying intent for query: "{query}"')
        if 'shortlist' in lower or 'match' in lower or 'candidate' in lower:
            intent = 'shortlist'
            reason = 'Query asks for candidate matching or shortlisting.'
        elif 'summary' in lower or 'describe' in lower:
            intent = 'summary'
            reason = 'Query asks for a summary description.'
        else:
            intent = 'help'
            reason = 'Query does not match a retrieval or summary intent.'
        return IntentClassification(intent=intent, confidence=0.91, reason=reason)

    def decide(self, intent: IntentClassification) -> DecisionOutput:
        if intent.intent == 'shortlist':
            action = 'retrieve'
            reason = 'Use retrieval and scoring for job-to-resume matching.'
        elif intent.intent == 'summary':
            action = 'direct'
            reason = 'Generate a direct summary from the language model.'
        else:
            action = 'direct'
            reason = 'Provide help or guidance directly.'
        self.trace.append(f'Decision: {action} ({reason})')
        return DecisionOutput(action=action, reason=reason)

    def build_resume_documents(self, resumes: List[tuple]) -> List[Document]:
        return [Document(page_content=text, metadata={'source': filename}) for filename, text in resumes]

    def execute_tool(self, job_description: str, resumes: List[tuple], top_k: int) -> ToolOutput:
        self.trace.append('Executing resume ranking tool.')
        resume_docs = self.build_resume_documents(resumes)
        ranked, source = rank_resumes(
            job_description,
            resume_docs,
            top_k=top_k,
            embedding_model_name=self.embedding_model_name,
            trace=self.trace,
        )
        candidates = []
        for item in ranked:
            candidates.append(CandidateScore(
                resume_id=item['resume_id'],
                name=item.get('name', item['resume_id'].replace('.txt', '')), 
                score=item['score'],
                match_summary=item['snippet']
            ))
        return ToolOutput(ranked_candidates=candidates, source=source)

    def run(self, query: str, job_description: str, resumes: List[tuple], top_k: int = 3) -> FinalResponse:
        intent = self.classify_intent(query)
        decision = self.decide(intent)

        if decision.action == 'retrieve':
            tool_output = self.execute_tool(job_description, resumes, top_k)
        else:
            self.trace.append('Generating direct response via Gemini.')
            prompt = f"Provide a concise answer for the user query: {query}\n\nJob Description:\n{job_description}"
            raw = self.llm(prompt)
            tool_output = ToolOutput(
                ranked_candidates=[],
                source='gemini-response'
            )
            self.trace.append(f'LLM response length: {len(raw)}')

        try:
            response = FinalResponse(
                intent=intent.intent,
                decision=decision,
                result=tool_output,
                trace=self.trace,
            )
        except ValidationError as exc:
            raise RuntimeError(f'Failed to validate final response schema: {exc}')

        return response

from typing import List, Optional
import re
from difflib import SequenceMatcher
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS


def extract_candidate_name(text: str) -> str:
    """Extract the candidate name from the resume text."""
    match = re.search(r'^Name:\s*(.+)$', text, re.IGNORECASE | re.MULTILINE)
    if match:
        return match.group(1).strip()
    return 'Unknown Candidate'


def rank_resumes(
    job_description: str,
    resumes: List[Document],
    top_k: int = 3,
    embedding_model_name: Optional[str] = None,
    trace: Optional[List[str]] = None,
) -> tuple[List[dict], str]:
    """Rank resumes using embeddings if available, otherwise fall back to text similarity."""
    if trace is not None:
        trace.append(f'Ranking resumes using embedding model: {embedding_model_name}')

    if embedding_model_name:
        try:
            embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model_name)

            # Manually embed each resume to avoid batch processing issues
            resume_embeddings = []
            for doc in resumes:
                try:
                    embed = embeddings.embed_query(doc.page_content)
                    resume_embeddings.append(embed)
                except Exception:
                    # If single embedding fails, fall back to text similarity
                    if trace is not None:
                        trace.append(f'Failed to embed individual resume: {doc.metadata.get("source", "unknown")}')
                    raise

            # Get job description embedding
            job_embedding = embeddings.embed_query(job_description)

            # Compute scores manually using cosine similarity
            import numpy as np
            from numpy.linalg import norm

            results = []
            for i, doc in enumerate(resumes):
                job_vec = np.array(job_embedding)
                resume_vec = np.array(resume_embeddings[i])

                # Cosine similarity
                similarity = np.dot(job_vec, resume_vec) / (norm(job_vec) * norm(resume_vec))

                results.append({
                    'resume_id': doc.metadata.get('source', 'unknown'),
                    'name': extract_candidate_name(doc.page_content),
                    'score': float(similarity),
                    'snippet': doc.page_content[:360].replace('\n', ' '),
                })

            # Sort by score descending
            results.sort(key=lambda x: x['score'], reverse=True)
            return results[:top_k], 'semantic-embeddings'
        except Exception as exc:
            if trace is not None:
                trace.append(f'Embedding ranking failed: {exc}')

    if trace is not None:
        trace.append('Falling back to text similarity ranking.')

    job_lower = job_description.lower()
    scored = []
    for doc in resumes:
        resume_text = doc.page_content.lower()
        score = SequenceMatcher(None, job_lower, resume_text).ratio()
        scored.append({
            'resume_id': doc.metadata.get('source', 'unknown'),
            'name': extract_candidate_name(doc.page_content),
            'score': score,
            'snippet': doc.page_content[:360].replace('\n', ' '),
        })

    scored.sort(key=lambda x: x['score'], reverse=True)
    return scored[:top_k], 'text-similarity-fallback'

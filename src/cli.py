import argparse
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path so we can import src modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_resumes, load_job_descriptions
from src.agent import ResumeAgent

load_dotenv()


def resolve_job_description(path: str) -> tuple[str, str]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f'Job description file not found: {file_path}')
    with open(file_path, 'r', encoding='utf-8') as f:
        return (file_path.name, f.read().strip())


def main() -> None:
    parser = argparse.ArgumentParser(description='Resume Shortlisting Assistant CLI')
    parser.add_argument('--job', type=str, required=True, help='Path to the job description text file')
    parser.add_argument('--top-k', type=int, default=3, help='Number of candidates to shortlist')
    parser.add_argument('--query', type=str, default='Please shortlist top candidates for this job description.', help='User query for the agent')
    args = parser.parse_args()

    google_api_key = os.getenv('GOOGLE_API_KEY')
    if not google_api_key:
        raise RuntimeError('Missing GOOGLE_API_KEY. Add it to your .env file or environment variables.')

    resumes = load_resumes()
    if not resumes:
        raise RuntimeError('No resumes loaded from data/resumes.')

    job_id, job_text = resolve_job_description(args.job)
    agent = ResumeAgent()
    response = agent.run(args.query, job_text, resumes, top_k=args.top_k)

    print(json.dumps(response.model_dump(), indent=2))


if __name__ == '__main__':
    main()

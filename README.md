# Resume Shortlisting Assistant (CLI)

A CLI-based agentic resume shortlisting assistant built for the capstone project.

## Overview
This project ingests resumes and job descriptions, uses a Gemini-powered RAG workflow, and generates structured candidate shortlists.

## Features
- CLI interface for job matching
- Sample resume and job description dataset
- Retrieval pipeline with vector store
- Structured JSON output and logging-ready traces

## Setup
1. Create and activate a Python environment
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set Gemini credentials in `.env` or environment variables:
   - `GOOGLE_API_KEY` (required)
   - `GOOGLE_PROJECT` (optional; only needed if your Google environment requires it)

## Usage
```bash
python src/cli.py --job data/jobs/job_description_1.txt --top-k 3
```

## Next steps
After setup, the agent can be extended with additional tools, ATS integration, or new candidate ranking strategies.

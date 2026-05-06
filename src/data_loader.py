import os
from typing import List, Tuple


def load_text_files(folder_path: str) -> List[Tuple[str, str]]:
    documents = []
    for filename in sorted(os.listdir(folder_path)):
        if not filename.lower().endswith('.txt'):
            continue
        file_path = os.path.join(folder_path, filename)
        with open(file_path, 'r', encoding='utf-8') as f:
            documents.append((filename, f.read().strip()))
    return documents


def load_resumes() -> List[Tuple[str, str]]:
    return load_text_files(os.path.join(os.path.dirname(__file__), '..', 'data', 'resumes'))


def load_job_descriptions() -> List[Tuple[str, str]]:
    return load_text_files(os.path.join(os.path.dirname(__file__), '..', 'data', 'jobs'))

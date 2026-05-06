from typing import List, Tuple, Optional
from langchain.docstore.document import Document
from langchain.embeddings import GoogleGeminiEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter


def build_vector_store(documents: List[Tuple[str, str]], embeddings_model_name: str = 'gemini-pro-embed') -> FAISS:
    raw_docs = []
    for doc_id, text in documents:
        metadata = {'source': doc_id}
        raw_docs.append(Document(page_content=text, metadata=metadata))

    splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.split_documents(raw_docs)

    embeddings = GoogleGeminiEmbeddings(model_name=embeddings_model_name)
    vector_store = FAISS.from_documents(docs, embeddings)
    return vector_store


def retrieve_top_documents(vector_store: FAISS, query: str, k: int = 5) -> List[Document]:
    results = vector_store.similarity_search(query, k=k)
    return results

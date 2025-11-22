import os
import shutil
import time
import gc
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import config

class VectorStore:
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        self.db = None

    def initialize_db(self):
        if os.path.exists(config.CHROMA_DB_DIR):
            self.db = Chroma(
                persist_directory=config.CHROMA_DB_DIR,
                embedding_function=self.embeddings
            )

    def _safe_clear_db(self):
        self.db = None
        gc.collect()
        if os.path.exists(config.CHROMA_DB_DIR):
            for i in range(5):
                try:
                    shutil.rmtree(config.CHROMA_DB_DIR)
                    break
                except PermissionError:
                    time.sleep(0.5)
                    gc.collect()

    def create_new_index(self, chunks):
        self._safe_clear_db()
        documents = []
        for chunk in chunks:
            doc = Document(
                page_content=chunk['content'],
                metadata={
                    'type': chunk['type'],
                    'source': chunk['source'],
                    'page': chunk['page'], 
                    'image_path': chunk['image_path'] if chunk['image_path'] else "None"
                }
            )
            documents.append(doc)
        
        self.db = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=config.CHROMA_DB_DIR
        )

    def search(self, query, k=4):
        if not self.db:
            self.initialize_db()
            if not self.db: return []
        
        results = self.db.similarity_search_with_relevance_scores(query, k=k)
        
        # Fallback if relevance scores aren't supported by the specific metric
        if not results:
            results = self.db.similarity_search_with_score(query, k=k)
            formatted_results = []
            for doc, score in results:
                similarity = 1 / (1 + score) 
                formatted_results.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    'score': similarity
                })
        else:
            # If we got relevance scores directly
            formatted_results = []
            for doc, score in results:
                formatted_results.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    'score': score
                })
            
        return formatted_results
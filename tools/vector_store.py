# tools/vector_store.py
import chromadb
from chromadb.utils import embedding_functions
from typing import List, Dict, Optional
import hashlib
from config import config

class VectorStore:
    """
    Local ChromaDB with Ollama embeddings
    Stores all retrieved content for semantic search
    """
    
    def __init__(self, collection_name: str = "research"):
        self.client = chromadb.PersistentClient(path="./chroma_db")
        
        # Use Ollama embeddings
        self.ef = embedding_functions.OllamaEmbeddingFunction(
            url=f"{config.ollama_base_url}/api/embeddings",
            model_name=config.embedding_model
        )
        
        # Fresh collection per research session
        try:
            self.client.delete_collection(collection_name)
        except:
            pass
            
        self.collection = self.client.create_collection(
            name=collection_name,
            embedding_function=self.ef,
            metadata={"hnsw:space": "cosine"}
        )
        
        self._id_counter = 0
    
    def add_documents(self, documents: List[Dict]) -> None:
        """Add retrieved docs to vector store"""
        if not documents:
            return
            
        texts, metadatas, ids = [], [], []
        
        for doc in documents:
            text = doc.get("snippet", "")
            if not text or len(text) < 50:
                continue
            
            chunks = self._chunk_text(text)
            
            for chunk in chunks:
                doc_id = f"doc_{self._id_counter}"
                self._id_counter += 1
                
                texts.append(chunk)
                metadatas.append({
                    "title": doc.get("title", "Unknown"),
                    "url": doc.get("url", ""),
                    "source": doc.get("source", "unknown"),
                })
                ids.append(doc_id)
        
        if texts:
            self.collection.add(
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
    
    def query(self, query: str, n_results: int = 5) -> List[Dict]:
        """Semantic search over stored documents"""
        try:
            db_count = self.collection.count()
            
            # PREVENT CRASH: Do not query if database is empty
            if db_count == 0:
                return []
                
            actual_n = min(n_results, db_count)
            if actual_n <= 0:
                return []

            results = self.collection.query(
                query_texts=[query],
                n_results=actual_n
            )
            
            docs = []
            if not results['documents'] or not results['documents'][0]:
                return docs
                
            for i, doc in enumerate(results['documents'][0]):
                docs.append({
                    "text": doc,
                    "metadata": results['metadatas'][0][i],
                    "distance": results['distances'][0][i]
                })
            return docs
        except Exception as e:
            print(f"[VectorStore Query Error] {e}")
            return []
    
    def _chunk_text(self, text: str) -> List[str]:
        """Simple sliding window chunking"""
        size = config.chunk_size
        overlap = config.chunk_overlap
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), size - overlap):
            chunk = ' '.join(words[i:i + size])
            if chunk:
                chunks.append(chunk)
        
        return chunks if chunks else [text]
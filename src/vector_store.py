from typing import List, Dict, Tuple
import os
import pickle
import faiss
import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document

class VectorStore:
    def __init__(self, persist_directory: str, collection_name: str, embedding_model: str):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.index_path = os.path.join(persist_directory, f"{collection_name}.faiss")
        self.metadata_path = os.path.join(persist_directory, f"{collection_name}_metadata.pkl")
        
        # Configure embeddings with safer multiprocessing settings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={
                'device': 'cpu',
                'trust_remote_code': False
            },
            encode_kwargs={
                'normalize_embeddings': True,
                'batch_size': 16
            }
        )
        
        self._ensure_directory_exists()
        self.vectorstore = self._load_or_create_vectorstore()
        
    def _ensure_directory_exists(self):
        """Ensure the persist directory exists"""
        os.makedirs(self.persist_directory, exist_ok=True)
        
    def _load_or_create_vectorstore(self):
        """Load existing FAISS vectorstore or create a new one"""
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            try:
                vectorstore = FAISS.load_local(
                    self.persist_directory, 
                    self.embeddings,
                    index_name=self.collection_name,
                    allow_dangerous_deserialization=True
                )
                print(f"Loaded existing FAISS index: {self.collection_name}")
                return vectorstore
            except Exception as e:
                print(f"Error loading existing index: {e}. Creating new one.")
        
        # Create empty vectorstore
        sample_text = ["Sample document for initialization"]
        sample_docs = [Document(page_content=text, metadata={"temp": True}) for text in sample_text]
        vectorstore = FAISS.from_documents(sample_docs, self.embeddings)
        
        # Remove the sample document
        vectorstore.delete([vectorstore.index_to_docstore_id[0]])
        
        return vectorstore
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to the FAISS vectorstore"""
        if not documents:
            return []
        
        batch_size = 50
        all_ids = []
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            try:
                if len(self.vectorstore.docstore._dict) == 0:
                    # First batch - create new vectorstore
                    self.vectorstore = FAISS.from_documents(batch, self.embeddings)
                else:
                    # Add to existing vectorstore
                    self.vectorstore.add_documents(batch)
                
                # Generate IDs for this batch
                batch_ids = [f"doc_{i+j}" for j in range(len(batch))]
                all_ids.extend(batch_ids)
                
                if i % 100 == 0:
                    print(f"Processed {i + len(batch)}/{len(documents)} documents")
                    
            except Exception as e:
                print(f"Error adding batch {i//batch_size + 1}: {e}")
                continue
        
        # Save the updated vectorstore
        self._save_vectorstore()
        return all_ids
    
    def _save_vectorstore(self):
        """Save the FAISS vectorstore to disk"""
        try:
            self.vectorstore.save_local(
                self.persist_directory,
                index_name=self.collection_name
            )
        except Exception as e:
            print(f"Error saving vectorstore: {e}")
    
    def similarity_search(self, query: str, k: int = 5, score_threshold: float = 0.0) -> List[Document]:
        """Perform similarity search using FAISS"""
        try:
            if len(self.vectorstore.docstore._dict) == 0:
                return []
            
            # Use similarity_search_with_score to get scores
            docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=k*2)
            
            # Filter by score threshold and return top k
            filtered_docs = [
                doc for doc, score in docs_with_scores 
                if score >= score_threshold
            ]
            
            return filtered_docs[:k]
            
        except Exception as e:
            print(f"Error in similarity search: {e}")
            return []
    
    def similarity_search_with_score(self, query: str, k: int = 5) -> List[Tuple[Document, float]]:
        """Perform similarity search with scores"""
        try:
            if len(self.vectorstore.docstore._dict) == 0:
                return []
            
            return self.vectorstore.similarity_search_with_score(query, k=k)
            
        except Exception as e:
            print(f"Error in similarity search with score: {e}")
            return []
    
    def search_by_content_type(self, query: str, content_type: str, k: int = 3) -> List[Document]:
        """Search documents by content type"""
        try:
            if len(self.vectorstore.docstore._dict) == 0:
                return []
            
            # Get more documents than needed to filter by content type
            all_docs = self.vectorstore.similarity_search(query, k=k*3)
            filtered_docs = [
                doc for doc in all_docs 
                if doc.metadata.get('content_type') == content_type
            ]
            return filtered_docs[:k]
        except Exception as e:
            print(f"Error in content type search: {e}")
            return []
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the FAISS collection"""
        try:
            doc_count = len(self.vectorstore.docstore._dict) if self.vectorstore else 0
            
            return {
                "document_count": doc_count,
                "collection_name": self.collection_name,
                "index_path": self.index_path
            }
        except Exception as e:
            return {
                "document_count": 0, 
                "collection_name": self.collection_name,
                "error": str(e)
            }
    
    def delete_collection(self):
        """Delete the FAISS collection"""
        try:
            if os.path.exists(self.index_path):
                os.remove(self.index_path)
            if os.path.exists(self.metadata_path):
                os.remove(self.metadata_path)
            
            # Remove any other FAISS-related files
            for file in os.listdir(self.persist_directory):
                if file.startswith(self.collection_name):
                    file_path = os.path.join(self.persist_directory, file)
                    if os.path.isfile(file_path):
                        os.remove(file_path)
                        
        except Exception as e:
            print(f"Error deleting collection: {e}")
    
    def get_all_documents(self) -> List[Document]:
        """Get all documents from the vectorstore"""
        try:
            if not self.vectorstore or len(self.vectorstore.docstore._dict) == 0:
                return []
            
            return list(self.vectorstore.docstore._dict.values())
        except Exception as e:
            print(f"Error getting all documents: {e}")
            return []
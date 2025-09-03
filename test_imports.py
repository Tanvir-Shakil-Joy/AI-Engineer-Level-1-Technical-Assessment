#!/usr/bin/env python3

import sys
sys.path.append('src')

try:
    print("Testing basic imports...")
    import os
    print("✓ os imported")
    
    import multiprocessing
    print("✓ multiprocessing imported")
    
    from config import Config
    print("✓ Config imported")
    
    from src.document_processor import DocumentProcessor
    print("✓ DocumentProcessor imported")
    
    from src.vector_store import VectorStore
    print("✓ VectorStore imported")
    
    from src.memory_manager import MemoryManager
    print("✓ MemoryManager imported")
    
    from src.rag_pipeline import RAGPipeline
    print("✓ RAGPipeline imported")
    
    from src.evaluation import RAGEvaluator
    print("✓ RAGEvaluator imported")
    
    print("\nAll imports successful!")
    
except Exception as e:
    print(f"✗ Error during import: {e}")
    import traceback
    traceback.print_exc()
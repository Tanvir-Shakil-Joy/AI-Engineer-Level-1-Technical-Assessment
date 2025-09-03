#!/usr/bin/env python3

import os
import sys

# Add the src directory to the path
sys.path.append('src')

try:
    print("Testing HuggingFaceEmbeddings import...")
    from langchain_huggingface import HuggingFaceEmbeddings
    print("✓ Import successful")
    
    print("Testing embeddings initialization...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={
            'device': 'cpu',
            'trust_remote_code': False
        },
        encode_kwargs={
            'normalize_embeddings': True,
            'batch_size': 32
        }
    )
    print("✓ Embeddings initialization successful")
    
    print("Testing simple encoding...")
    test_text = "This is a test sentence."
    result = embeddings.embed_query(test_text)
    print(f"✓ Encoding successful, vector dimension: {len(result)}")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
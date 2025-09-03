import os
import sys
import multiprocessing

# Disable tokenizers parallelism to prevent segmentation faults on macOS
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from config import Config
from src.document_processor import DocumentProcessor
from src.vector_store import VectorStore
from src.memory_manager import MemoryManager
from src.rag_pipeline import RAGPipeline
from src.evaluation import RAGEvaluator

def setup_knowledge_base():
    try:
        doc_processor = DocumentProcessor(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP
        )
        
        pdf_path = "HSC26-Bangla1st-Paper.pdf"
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        print("Initializing vector store...")
        vector_store = VectorStore(
            persist_directory=Config.VECTOR_DB_PATH,
            collection_name=Config.COLLECTION_NAME,
            embedding_model=Config.EMBEDDING_MODEL
        )
        
        stats = vector_store.get_collection_stats()
        print(f"Current vector database: {stats['document_count']} documents")
        
        if stats["document_count"] == 0:
            print("Processing PDF and creating vector database...")
            documents = doc_processor.process_pdf(pdf_path)
            vector_store.add_documents(documents)
            print(f"Added {len(documents)} documents to vector database")
        
        return vector_store
    except Exception as e:
        print(f"Error in setup_knowledge_base: {e}")
        sys.exit(1)

def initialize_rag_system():
    try:
        print("Validating configuration...")
        Config.validate_config()
        
        print("Setting up knowledge base...")
        vector_store = setup_knowledge_base()
        
        print("Initializing memory manager...")
        memory_manager = MemoryManager(short_term_size=Config.SHORT_TERM_MEMORY_SIZE)
        
        print("Creating RAG pipeline...")
        rag_pipeline = RAGPipeline(
            vector_store=vector_store,
            memory_manager=memory_manager,
            github_token=Config.GITHUB_TOKEN,
            github_endpoint=Config.GITHUB_ENDPOINT,
            model_name=Config.LLM_MODEL,
            site_url=Config.SITE_URL,
            site_name=Config.SITE_NAME
        )
        
        print("RAG system initialized successfully!")
        return rag_pipeline
    except Exception as e:
        print(f"Error initializing RAG system: {e}")
        sys.exit(1)

def run_evaluation(rag_pipeline):
    try:
        print("Starting evaluation...")
        evaluator = RAGEvaluator(rag_pipeline)
        evaluation_results = evaluator.run_test_cases()
        
        print("Generating evaluation report...")
        report = evaluator.generate_evaluation_report(evaluation_results)
        with open("evaluation_report.txt", "w", encoding="utf-8") as f:
            f.write(report)
        
        print("Evaluation completed successfully!")
        return evaluation_results
    except Exception as e:
        print(f"Error during evaluation: {e}")
        return None

def main():
    try:
        print("Starting RAG system...")
        rag_pipeline = initialize_rag_system()
        
        print("Running evaluation...")
        run_evaluation(rag_pipeline)
        
        print("Setting up API...")
        from src.api import set_rag_pipeline
        set_rag_pipeline(rag_pipeline)
        
        print("System ready!")
        return rag_pipeline
    except KeyboardInterrupt:
        print("\nShutdown requested by user")
        sys.exit(0)
    except Exception as e:
        print(f"Fatal error in main: {e}")
        sys.exit(1)

if __name__ == "__main__":
    # Fix for multiprocessing issues on macOS
    multiprocessing.set_start_method('spawn', force=True)
    rag_pipeline = main()
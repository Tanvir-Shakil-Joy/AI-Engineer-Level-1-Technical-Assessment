import streamlit as st
import os
from config import Config
from main import initialize_rag_system
from src.evaluation import RAGEvaluator

st.set_page_config(
    page_title="Multilingual RAG System",
    page_icon="🤖",
    layout="wide"
)

@st.cache_resource
def get_rag_system():
    return initialize_rag_system()

def main():
    st.title("🤖 Multilingual RAG System")
    st.markdown("Ask questions in **English** or **Bengali** about HSC Bangla textbook")
    
    rag_pipeline = get_rag_system()
    
    with st.sidebar:
        st.header("📊 System Stats")
        
        stats = rag_pipeline.vector_store.get_collection_stats()
        st.metric("Documents", stats["document_count"])
        
        memory_stats = rag_pipeline.memory_manager.get_conversation_summary()
        st.metric("Conversations", memory_stats["total_interactions"])
        
        if st.button("🧹 Clear Memory"):
            rag_pipeline.memory_manager.clear_short_term_memory()
            st.success("Memory cleared!")
        
        if st.button("🔍 Run Evaluation"):
            with st.spinner("Running evaluation..."):
                evaluator = RAGEvaluator(rag_pipeline)
                results = evaluator.run_test_cases()
                
                avg_scores = results.get("average_scores", {})
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Groundedness", f"{avg_scores.get('avg_groundedness', 0):.3f}")
                with col2:
                    st.metric("Relevance", f"{avg_scores.get('avg_relevance', 0):.3f}")
                with col3:
                    st.metric("Accuracy", f"{avg_scores.get('avg_overall_accuracy', 0):.3f}")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if prompt := st.chat_input("Ask your question in English or Bengali..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = rag_pipeline.process_query(prompt)
                response = result["response"]
                st.markdown(response)
                
                retrieved_docs = rag_pipeline.retrieve_documents(prompt)
                evaluation = rag_pipeline.evaluate_response(prompt, response, retrieved_docs)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Documents", result["retrieved_documents_count"])
                with col2:
                    st.metric("Groundedness", f"{evaluation['groundedness']:.3f}")
                with col3:
                    st.metric("Relevance", f"{evaluation['relevance']:.3f}")
                
                st.session_state.messages.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    main()
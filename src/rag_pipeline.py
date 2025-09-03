import os
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain.schema import Document
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from .vector_store import VectorStore
from .memory_manager import MemoryManager

class RAGPipeline:
    def __init__(self, vector_store: VectorStore, memory_manager: MemoryManager, 
                 github_token: str = None, github_endpoint: str = "https://models.github.ai/inference", 
                 model_name: str = "openai/gpt-4.1-nano",
                 site_url: str = "http://localhost:8501",
                 site_name: str = "Multilingual RAG System"):
        self.vector_store = vector_store
        self.memory_manager = memory_manager
        
        # Set GitHub token in environment
        if github_token:
            os.environ["GITHUB_TOKEN"] = github_token
        
        token = os.environ.get("GITHUB_TOKEN", "")
        endpoint = github_endpoint
        
        try:
            self.llm = ChatOpenAI(
                model=model_name,
                base_url=endpoint,
                api_key=token,
                temperature=0.7
            )
        except Exception as e:
            print(f"Warning: Error initializing LLM: {e}")
            # Fallback to a simple model if available
            try:
                self.llm = ChatOpenAI(
                    model="openai/gpt-3.5-turbo",
                    base_url=endpoint,
                    api_key=token,
                    temperature=0.7
                )
                print("Using fallback model: openai/gpt-3.5-turbo")
            except Exception as e2:
                print(f"Critical error: Could not initialize LLM: {e2}")
                raise
        
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question", "conversation_history"],
            template="""আপনি একজন HSC বাংলা সাহিত্যের বিশেষজ্ঞ। প্রদত্ত তথ্য থেকে সুনির্দিষ্ট ও সংক্ষিপ্ত উত্তর দিন।

পূর্ববর্তী কথোপকথন:
{conversation_history}

পাঠ্যবই থেকে প্রাসঙ্গিক তথ্য:
{context}

প্রশ্ন: {question}

নির্দেশনা:
- শুধুমাত্র প্রদত্ত তথ্য থেকে উত্তর দিন
- অতি সংক্ষিপ্ত ও সুনির্দিষ্ট উত্তর দিন (১-৩ শব্দ)
- অপ্রয়োজনীয় ব্যাখ্যা এড়িয়ে চলুন
- যদি উত্তর না পান তাহলে "তথ্য নেই" বলুন

উদাহরণ:
প্রশ্ন: অনুপমের ভাষায় সুপুরুষ কাকে বলা হয়েছে?
উত্তর: শুম্ভুনাথ

প্রশ্ন: কাকে অনুপমের ভাগ্য দেবতা বলে উল্লেখ করা হয়েছে?
উত্তর: মামাকে

প্রশ্ন: বিয়ের সময় কল্যাণীর প্রকৃত বয়স কত ছিল?
উত্তর: ১৫ বছর

উত্তর:"""
        )
        
        # Initialize LLMChain with the prompt and LLM
        self.chain = LLMChain(llm=self.llm, prompt=self.prompt_template)
    
    def smart_retrieve_documents(self, query: str, k: int = 5) -> List[Document]:
        primary_docs = self.vector_store.similarity_search(query, k=k, score_threshold=0.6)
        
        if any(word in query.lower() for word in ['কী', 'কে', 'কোথায়', 'কেন', 'কিভাবে', 'what', 'who', 'where', 'why', 'how']):
            question_docs = self.vector_store.search_by_content_type(query, 'question', k=2)
            primary_docs.extend(question_docs)
        
        if any(word in query.lower() for word in ['বলেছে', 'বলল', 'কথা', 'dialogue', 'said', 'conversation']):
            dialogue_docs = self.vector_store.search_by_content_type(query, 'dialogue', k=2)
            primary_docs.extend(dialogue_docs)
        
        seen_content = set()
        unique_docs = []
        for doc in primary_docs:
            content_hash = hash(doc.page_content[:100])
            if content_hash not in seen_content:
                seen_content.add(content_hash)
                unique_docs.append(doc)
        
        return unique_docs[:k]
    
    def retrieve_documents(self, query: str, k: int = 5, score_threshold: float = 0.7) -> List[Document]:
        return self.smart_retrieve_documents(query, k)
    
    def generate_response(self, query: str, retrieved_docs: List[Document]) -> str:
        sorted_docs = sorted(retrieved_docs, key=lambda x: (x.metadata.get('page', 0), x.metadata.get('chunk_id', 0)))
        
        context = "\n\n".join([
            f"[পৃষ্ঠা {doc.metadata.get('page', '?')}] {doc.page_content}" 
            for doc in sorted_docs
        ])
        
        conversation_history = self.memory_manager.get_short_term_context()
        
        prompt = self.prompt_template.format(
            context=context,
            question=query,
            conversation_history=conversation_history
        )
        
        try:
            response = self.llm.invoke(prompt)
            if hasattr(response, 'content'):
                answer = response.content.strip()
            else:
                answer = str(response).strip()
            
            answer = self._clean_answer(answer)
            return answer
            
        except Exception as e:
            print(f"Error generating response: {e}")
            return "তথ্য নেই"
    
    def _clean_answer(self, answer: str) -> str:
        answer = answer.replace("উত্তর:", "").strip()
        answer = answer.replace("Answer:", "").strip()
        
        lines = answer.split('\n')
        clean_answer = lines[0].strip()
        
        if len(clean_answer.split()) > 10:
            words = clean_answer.split()
            clean_answer = ' '.join(words[:5])
        
        return clean_answer
    
    def process_query(self, query: str) -> Dict[str, Any]:
        retrieved_docs = self.smart_retrieve_documents(query)
        response = self.generate_response(query, retrieved_docs)
        
        retrieved_docs_info = [
            {
                "content": doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                "metadata": doc.metadata,
                "page": doc.metadata.get('page', '?'),
                "type": doc.metadata.get('content_type', 'paragraph')
            }
            for doc in retrieved_docs
        ]
        
        self.memory_manager.add_interaction(
            user_query=query,
            assistant_response=response,
            retrieved_docs=retrieved_docs_info
        )
        
        return {
            "query": query,
            "response": response,
            "retrieved_documents_count": len(retrieved_docs),
            "retrieved_documents": retrieved_docs_info,
            "memory_stats": self.memory_manager.get_conversation_summary()
        }
    
    def evaluate_response(self, query: str, response: str, retrieved_docs: List[Document]) -> Dict[str, float]:
        context = " ".join([doc.page_content for doc in retrieved_docs])
        groundedness_score = self._calculate_groundedness(response, context)
        relevance_score = self._calculate_relevance(query, retrieved_docs)
        completeness_score = self._calculate_completeness(response)
        
        return {
            "groundedness": groundedness_score,
            "relevance": relevance_score,
            "completeness": completeness_score,
            "overall_score": (groundedness_score + relevance_score + completeness_score) / 3
        }
    
    def _calculate_groundedness(self, response: str, context: str) -> float:
        if not response or not context:
            return 0.0
        
        response_words = set(response.lower().split())
        context_words = set(context.lower().split())
        
        if len(response_words) == 0:
            return 0.0
        
        overlap = len(response_words.intersection(context_words))
        return min(overlap / len(response_words) * 1.2, 1.0)
    
    def _calculate_relevance(self, query: str, retrieved_docs: List[Document]) -> float:
        if not retrieved_docs:
            return 0.0
        
        query_words = set(query.lower().split())
        total_relevance = 0.0
        
        for doc in retrieved_docs:
            doc_words = set(doc.page_content.lower().split())
            if len(query_words) > 0:
                overlap = len(query_words.intersection(doc_words))
                relevance = overlap / len(query_words)
                
                if doc.metadata.get('content_type') == 'dialogue' and any(word in query.lower() for word in ['বলেছে', 'বলল', 'said']):
                    relevance *= 1.3
                elif doc.metadata.get('content_type') == 'question' and any(word in query.lower() for word in ['কী', 'কে', 'what', 'who']):
                    relevance *= 1.3
                
                total_relevance += relevance
        
        return min(total_relevance / len(retrieved_docs), 1.0)
    
    def _calculate_completeness(self, response: str) -> float:
        if not response:
            return 0.0
        
        length_score = min(len(response) / 50, 1.0)
        sentence_endings = response.count('.') + response.count('।') + response.count('!') + response.count('?')
        structure_score = min(sentence_endings / 1, 1.0)
        
        return (length_score + structure_score) / 2
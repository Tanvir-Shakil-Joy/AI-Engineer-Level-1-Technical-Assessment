from typing import List, Dict, Any
import numpy as np
from langchain.schema import Document

class RAGEvaluator:
    def __init__(self, rag_pipeline):
        self.rag_pipeline = rag_pipeline
        self.test_cases = [
            {
                "query": "অনুপমের ভাষায় সুপুরুষ কাকে বলা হয়েছে?",
                "expected_answer": "শুম্ভুনাথ",
                "keywords": ["শুম্ভুনাথ", "সুপুরুষ", "অনুপম"]
            },
            {
                "query": "কাকে অনুপমের ভাগ্য দেবতা বলে উল্লেখ করা হয়েছে?",
                "expected_answer": "মামাকে",
                "keywords": ["মামা", "ভাগ্য দেবতা", "অনুপম"]
            },
            {
                "query": "বিয়ের সময় কল্যাণীর প্রকৃত বয়স কত ছিল?",
                "expected_answer": "১৫ বছর",
                "keywords": ["কল্যাণী", "বয়স", "১৫", "বিয়ে"]
            }
        ]
    
    def evaluate_groundedness(self, response: str, retrieved_docs: List[Document]) -> float:
        if not response or not retrieved_docs:
            return 0.0
        
        context = " ".join([doc.page_content for doc in retrieved_docs])
        response_tokens = set(response.lower().split())
        context_tokens = set(context.lower().split())
        
        if len(response_tokens) == 0:
            return 0.0
        
        overlap = len(response_tokens.intersection(context_tokens))
        return min(overlap / len(response_tokens), 1.0)
    
    def evaluate_relevance(self, query: str, retrieved_docs: List[Document]) -> float:
        if not retrieved_docs:
            return 0.0
        
        query_tokens = set(query.lower().split())
        relevance_scores = []
        
        for doc in retrieved_docs:
            doc_tokens = set(doc.page_content.lower().split())
            if len(query_tokens) > 0:
                overlap = len(query_tokens.intersection(doc_tokens))
                relevance = overlap / len(query_tokens)
                relevance_scores.append(relevance)
        
        return np.mean(relevance_scores) if relevance_scores else 0.0
    
    def evaluate_answer_accuracy(self, response: str, expected_answer: str, keywords: List[str]) -> Dict[str, float]:
        response_lower = response.lower()
        expected_lower = expected_answer.lower()
        
        exact_match = 1.0 if expected_lower in response_lower else 0.0
        keyword_matches = sum(1 for keyword in keywords if keyword.lower() in response_lower)
        keyword_score = keyword_matches / len(keywords) if keywords else 0.0
        
        response_tokens = set(response_lower.split())
        expected_tokens = set(expected_lower.split())
        
        if len(expected_tokens) > 0:
            semantic_score = len(response_tokens.intersection(expected_tokens)) / len(expected_tokens)
        else:
            semantic_score = 0.0
        
        return {
            "exact_match": exact_match,
            "keyword_score": keyword_score,
            "semantic_score": semantic_score,
            "overall_accuracy": (exact_match + keyword_score + semantic_score) / 3
        }
    
    def evaluate_single_query(self, query: str, expected_answer: str = None, keywords: List[str] = None) -> Dict[str, Any]:
        result = self.rag_pipeline.process_query(query)
        response = result["response"]
        retrieved_docs = self.rag_pipeline.retrieve_documents(query)
        
        groundedness = self.evaluate_groundedness(response, retrieved_docs)
        relevance = self.evaluate_relevance(query, retrieved_docs)
        
        evaluation_result = {
            "query": query,
            "response": response,
            "groundedness": groundedness,
            "relevance": relevance,
            "retrieved_docs_count": len(retrieved_docs)
        }
        
        if expected_answer and keywords:
            accuracy_metrics = self.evaluate_answer_accuracy(response, expected_answer, keywords)
            evaluation_result.update(accuracy_metrics)
        
        return evaluation_result
    
    def run_test_cases(self) -> Dict[str, Any]:
        results = []
        total_scores = {
            "groundedness": [],
            "relevance": [],
            "exact_match": [],
            "keyword_score": [],
            "semantic_score": [],
            "overall_accuracy": []
        }
        
        for test_case in self.test_cases:
            result = self.evaluate_single_query(
                query=test_case["query"],
                expected_answer=test_case["expected_answer"],
                keywords=test_case["keywords"]
            )
            
            results.append(result)
            
            for metric in total_scores.keys():
                if metric in result:
                    total_scores[metric].append(result[metric])
        
        average_scores = {}
        for metric, scores in total_scores.items():
            if scores:
                average_scores[f"avg_{metric}"] = np.mean(scores)
        
        evaluation_summary = {
            "test_cases_count": len(self.test_cases),
            "individual_results": results,
            "average_scores": average_scores,
            "overall_performance": np.mean([
                average_scores.get("avg_groundedness", 0),
                average_scores.get("avg_relevance", 0),
                average_scores.get("avg_overall_accuracy", 0)
            ])
        }
        
        return evaluation_summary
    
    def generate_evaluation_report(self, evaluation_results: Dict[str, Any]) -> str:
        report = []
        report.append("=== RAG System Evaluation Report ===\n")
        
        overall_perf = evaluation_results.get("overall_performance", 0)
        report.append(f"Overall Performance Score: {overall_perf:.3f}\n")
        
        avg_scores = evaluation_results.get("average_scores", {})
        report.append("Average Scores:")
        for metric, score in avg_scores.items():
            report.append(f"  {metric}: {score:.3f}")
        report.append("")
        
        report.append("Individual Test Case Results:")
        for i, result in enumerate(evaluation_results.get("individual_results", []), 1):
            report.append(f"\nTest Case {i}:")
            report.append(f"  Query: {result.get('query', 'N/A')}")
            report.append(f"  Response: {result.get('response', 'N/A')[:100]}...")
            report.append(f"  Groundedness: {result.get('groundedness', 0):.3f}")
            report.append(f"  Relevance: {result.get('relevance', 0):.3f}")
            if 'exact_match' in result:
                report.append(f"  Exact Match: {result.get('exact_match', 0):.3f}")
                report.append(f"  Keyword Score: {result.get('keyword_score', 0):.3f}")
                report.append(f"  Overall Accuracy: {result.get('overall_accuracy', 0):.3f}")
        
        return "\n".join(report)
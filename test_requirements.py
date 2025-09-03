from main import initialize_rag_system

def test_specific_answers():
    rag_pipeline = initialize_rag_system()
    
    test_cases = [
        {
            "query": "অনুপমের ভাষায় সুপুরুষ কাকে বলা হয়েছে?",
            "expected": "শুম্ভুনাথ"
        },
        {
            "query": "কাকে অনুপমের ভাগ্য দেবতা বলে উল্লেখ করা হয়েছে?",
            "expected": "মামাকে"
        },
        {
            "query": "বিয়ের সময় কল্যাণীর প্রকৃত বয়স কত ছিল?",
            "expected": "১৫ বছর"
        }
    ]
    
    print("=== Specific Answer Testing ===\n")
    
    for i, case in enumerate(test_cases, 1):
        print(f"Test {i}:")
        print(f"প্রশ্ন: {case['query']}")
        
        result = rag_pipeline.process_query(case['query'])
        actual_response = result['response']
        
        print(f"প্রত্যাশিত: {case['expected']}")
        print(f"প্রাপ্ত: {actual_response}")
        
        is_correct = case['expected'].lower() in actual_response.lower()
        print(f"সঠিক: {'✓' if is_correct else '✗'}")
        print(f"ডকুমেন্ট: {result['retrieved_documents_count']}")
        print("-" * 60)

if __name__ == "__main__":
    test_specific_answers()
from typing import List, Dict, Any
from collections import deque

class MemoryManager:
    def __init__(self, short_term_size: int = 10):
        self.short_term_memory = deque(maxlen=short_term_size)
        self.conversation_count = 0
    
    def add_interaction(self, user_query: str, assistant_response: str, retrieved_docs: List[Dict] = None):
        interaction = {
            "user_query": user_query,
            "assistant_response": assistant_response,
            "retrieved_docs": retrieved_docs or [],
            "timestamp": self.conversation_count
        }
        
        self.short_term_memory.append(interaction)
        self.conversation_count += 1
    
    def get_short_term_context(self, max_interactions: int = 3) -> str:
        if not self.short_term_memory:
            return ""
        
        recent_interactions = list(self.short_term_memory)[-max_interactions:]
        context_parts = []
        
        for interaction in recent_interactions:
            context_parts.append(f"User: {interaction['user_query']}")
            context_parts.append(f"Assistant: {interaction['assistant_response']}")
        
        return "\n".join(context_parts)
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        return {
            "total_interactions": self.conversation_count,
            "short_term_memory_size": len(self.short_term_memory),
            "recent_queries": [interaction["user_query"] for interaction in list(self.short_term_memory)[-3:]]
        }
    
    def clear_short_term_memory(self):
        self.short_term_memory.clear()
    
    def get_all_interactions(self) -> List[Dict]:
        return list(self.short_term_memory)
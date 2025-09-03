import re
from typing import List, Dict, Tuple
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

class DocumentProcessor:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "।", "।।", ".", "!", "?", ";", ":", ",", " ", ""]
        )
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Tuple[str, int]]:
        reader = PdfReader(pdf_path)
        pages_text = []
        
        for page_num, page in enumerate(reader.pages, 1):
            try:
                text = page.extract_text()
                if text.strip():
                    pages_text.append((text, page_num))
            except Exception as e:
                print(f"Error extracting page {page_num}: {e}")
                continue
        
        return pages_text
    
    def clean_bangla_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'([।!?])\s*([।!?])', r'\1', text)
        text = re.sub(r'([।!?])\s*([a-zA-Zঅ-হ])', r'\1 \2', text)
        text = re.sub(r'\n\d+\n', '\n', text)
        text = re.sub(r'^\d+$', '', text, flags=re.MULTILINE)
        text = re.sub(r'^পৃষ্ঠা\s*\d+.*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'^অধ্যায়\s*[০-৯\d]+.*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)
        text = re.sub(r'([অ-হ])\s+([ঁ-ৃে-্])', r'\1\2', text)
        return text.strip()
    
    def extract_structured_content(self, text: str, page_num: int) -> List[Dict]:
        content_blocks = []
        paragraphs = text.split('\n\n')
        
        for i, paragraph in enumerate(paragraphs):
            paragraph = paragraph.strip()
            if len(paragraph) < 20:
                continue
            
            content_type = "paragraph"
            
            if paragraph.startswith('"') or paragraph.startswith('"') or paragraph.startswith('—'):
                content_type = "dialogue"
            
            if paragraph.endswith('?') or paragraph.endswith('।'):
                if any(word in paragraph for word in ['কী', 'কে', 'কোথায়', 'কেন', 'কিভাবে']):
                    content_type = "question"
            
            content_blocks.append({
                "content": paragraph,
                "type": content_type,
                "page": page_num,
                "paragraph_index": i
            })
        
        return content_blocks
    
    def create_smart_chunks(self, content_blocks: List[Dict]) -> List[Document]:
        documents = []
        current_chunk = ""
        current_metadata = {}
        chunk_id = 0
        
        for block in content_blocks:
            content = block["content"]
            
            if len(current_chunk) + len(content) > self.chunk_size and current_chunk:
                if len(current_chunk.strip()) > 50:
                    documents.append(Document(
                        page_content=current_chunk.strip(),
                        metadata={
                            **current_metadata,
                            "chunk_id": chunk_id,
                            "chunk_size": len(current_chunk)
                        }
                    ))
                    chunk_id += 1
                
                overlap_text = current_chunk[-self.chunk_overlap:] if len(current_chunk) > self.chunk_overlap else current_chunk
                current_chunk = overlap_text + "\n\n" + content
            else:
                if current_chunk:
                    current_chunk += "\n\n" + content
                else:
                    current_chunk = content
            
            current_metadata = {
                "source": block.get("source", ""),
                "page": block["page"],
                "content_type": block["type"],
                "document_type": "bangla_textbook"
            }
        
        if current_chunk.strip() and len(current_chunk.strip()) > 50:
            documents.append(Document(
                page_content=current_chunk.strip(),
                metadata={
                    **current_metadata,
                    "chunk_id": chunk_id,
                    "chunk_size": len(current_chunk)
                }
            ))
        
        return documents
    
    def process_pdf(self, pdf_path: str) -> List[Document]:
        pages_text = self.extract_text_from_pdf(pdf_path)
        all_content_blocks = []
        
        for text, page_num in pages_text:
            cleaned_text = self.clean_bangla_text(text)
            if cleaned_text:
                content_blocks = self.extract_structured_content(cleaned_text, page_num)
                for block in content_blocks:
                    block["source"] = pdf_path
                all_content_blocks.extend(content_blocks)
        
        documents = self.create_smart_chunks(all_content_blocks)
        print(f"Processed {len(pages_text)} pages into {len(documents)} intelligent chunks")
        return documents
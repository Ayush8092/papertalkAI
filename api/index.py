import os
import re
import warnings
import asyncio
from typing import List, Dict, Tuple, Optional
from datetime import datetime
import json
import io
import urllib.request
from functools import lru_cache

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import numpy as np

# NLP and Transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
import torch

# Vector Database
import faiss

# Paper Retrieval
import arxiv

# PDF Processing
import PyPDF2

# Audio
import whisper

# Suppress warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration settings for PaperTalkAI"""
    
    WHISPER_MODEL = "base"
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    QA_MODEL = "google/flan-t5-base"
    
    MAX_PAPERS_TO_FETCH = 10
    MAX_PAPERS_TO_DISPLAY = 5
    MAX_CHUNKS_FOR_CONTEXT = 3
    CHUNK_SIZE = 2500
    CHUNK_OVERLAP = 50
    EMBEDDING_DIM = 400
    
    SIMPLIFICATION_PROMPT = """Explain the following research content in simple, easy-to-understand language. 
Avoid jargon and use examples where possible.

Context from paper: {context}

Question: {question}

Provide a clear, simplified answer:"""

config = Config()

# ============================================================================
# INITIALIZE MODELS (Lazy Loading)
# ============================================================================

_models_cache = {}

def get_whisper_model():
    if 'whisper' not in _models_cache:
        print("Loading Whisper model...")
        _models_cache['whisper'] = whisper.load_model(config.WHISPER_MODEL)
    return _models_cache['whisper']

def get_embedding_model():
    if 'embedding' not in _models_cache:
        print("Loading embedding model...")
        _models_cache['embedding'] = SentenceTransformer(config.EMBEDDING_MODEL)
    return _models_cache['embedding']

def get_qa_model():
    if 'qa_tokenizer' not in _models_cache:
        print("Loading QA model...")
        _models_cache['qa_tokenizer'] = AutoTokenizer.from_pretrained(config.QA_MODEL)
        _models_cache['qa_model'] = AutoModelForSeq2SeqLM.from_pretrained(config.QA_MODEL)
    return _models_cache['qa_tokenizer'], _models_cache['qa_model']

# ============================================================================
# TEXT PROCESSING
# ============================================================================

class TextProcessor:
    """Handles text chunking and processing"""
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s.,;:!?()\-]', '', text)
        return text.strip()
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks"""
        text = self.clean_text(text)
        chunks = []
        
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunk = text[start:end]
            
            if end < len(text):
                last_period = chunk.rfind('.')
                last_question = chunk.rfind('?')
                last_exclamation = chunk.rfind('!')
                
                boundary = max(last_period, last_question, last_exclamation)
                if boundary > self.chunk_size * 0.5:
                    chunk = text[start:start + boundary + 1]
                    start = start + boundary + 1 - self.overlap
                else:
                    start = end - self.overlap
            else:
                start = end
            
            if chunk.strip():
                chunks.append(chunk.strip())
        
        return chunks

text_processor = TextProcessor()

# ============================================================================
# PAPER RETRIEVAL
# ============================================================================

class PaperRetriever:
    """Handles arXiv paper search and retrieval"""
    
    def __init__(self):
        self.client = arxiv.Client()
    
    def parse_year_from_query(self, query: str) -> Tuple[str, Optional[str], Optional[str]]:
        """Extract year filter from query"""
        year_patterns = [
            r'from\s+(\d{4})\s+to\s+(\d{4})',
            r'between\s+(\d{4})\s+and\s+(\d{4})',
            r'in\s+(\d{4})',
            r'(\d{4})\s+to\s+(\d{4})',
            r'published\s+in\s+(\d{4})',
            r'(\d{4})',
        ]
        
        start_year = None
        end_year = None
        cleaned_query = query.lower()
        
        for pattern in year_patterns:
            match = re.search(pattern, cleaned_query, re.IGNORECASE)
            if match:
                if len(match.groups()) == 2:
                    start_year = match.group(1)
                    end_year = match.group(2)
                else:
                    start_year = match.group(1)
                    end_year = match.group(1)
                
                cleaned_query = re.sub(pattern, '', cleaned_query, flags=re.IGNORECASE)
                break
        
        cleaned_query = ' '.join(cleaned_query.split())
        return cleaned_query, start_year, end_year
    
    def search_papers(self, query: str, max_results: int = 10) -> List[Dict]:
        """Search for papers on arXiv"""
        cleaned_query, start_year, end_year = self.parse_year_from_query(query)
        
        try:
            search = arxiv.Search(
                query=cleaned_query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance
            )
            
            papers = []
            for result in self.client.results(search):
                pub_year = result.published.year
                
                if start_year:
                    if end_year:
                        if not (int(start_year) <= pub_year <= int(end_year)):
                            continue
                    else:
                        if pub_year != int(start_year):
                            continue
                
                paper_info = {
                    'id': result.entry_id,
                    'title': result.title,
                    'authors': [author.name for author in result.authors],
                    'summary': result.summary,
                    'published': result.published.strftime('%Y-%m-%d'),
                    'pdf_url': result.pdf_url,
                    'categories': result.categories,
                    'year': pub_year
                }
                papers.append(paper_info)
            
            return papers
        except Exception as e:
            print(f"Error searching papers: {str(e)}")
            return []
    
    def download_paper_pdf(self, pdf_url: str) -> Optional[str]:
        """Download and extract text from PDF"""
        try:
            response = urllib.request.urlopen(pdf_url, timeout=10)
            pdf_data = response.read()
            
            pdf_file = io.BytesIO(pdf_data)
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            
            text = ""
            for page_num in range(min(len(pdf_reader.pages), 10)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text()
            
            return text if text else None
        except Exception as e:
            print(f"Could not download PDF: {str(e)}")
            return None

paper_retriever = PaperRetriever()

# ============================================================================
# RAG SYSTEM
# ============================================================================

class RAGSystem:
    """Implements RAG using FAISS vector database"""
    
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model
        self.index = None
        self.chunks = []
        self.paper_metadata = {}
    
    def build_index(self, paper_content: str, paper_info: Dict) -> bool:
        """Build FAISS index from paper content"""
        self.chunks = text_processor.chunk_text(paper_content)
        
        if not self.chunks:
            return False
        
        embeddings = self.embedding_model.encode(
            self.chunks,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        dimension = embeddings.shape
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings.astype('float32'))
        
        self.paper_metadata = paper_info
        return True
    
    def retrieve_relevant_chunks(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve most relevant chunks for a query"""
        if self.index is None:
            return []
        
        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True
        ).astype('float32')
        
        distances, indices = self.index.search(query_embedding, min(top_k, len(self.chunks)))
        
        results = []
        for dist, idx in zip(distances, indices):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(dist)))
        
        return results

# ============================================================================
# QUESTION ANSWERING
# ============================================================================

class QuestionAnswerer:
    """Handles question answering with simplification"""
    
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
    
    def generate_answer(self, question: str, context: str, simplify: bool = True) -> str:
        """Generate answer from question and context"""
        if simplify:
            prompt = config.SIMPLIFICATION_PROMPT.format(
                context=context,
                question=question
            )
        else:
            prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"
        
        inputs = self.tokenizer(
            prompt,
            max_length=1500,
            truncation=True,
            return_tensors="pt"
        )
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=200,
                min_length=30,
                num_beams=2,
                temperature=0.7,
                do_sample=True,
                top_p=0.9
            )
        
        answer = self.tokenizer.decode(outputs, skip_special_tokens=True)
        return answer.strip()

# ============================================================================
# FASTAPI APP
# ============================================================================

app = FastAPI(title="PaperTalkAI", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
app.mount("/static", StaticFiles(directory="public"), name="static")

# ============================================================================
# GLOBAL STATE
# ============================================================================

session_state = {
    "papers": [],
    "selected_papers": {},  # paper_id -> RAGSystem
    "session_history": []
}

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint - serve HTML"""
    with open("public/index.html", "r") as f:
        return f.read()

@app.post("/api/search")
async def search_papers(query: str):
    """Search papers by query"""
    if not query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    papers = paper_retriever.search_papers(query, max_results=config.MAX_PAPERS_TO_FETCH)
    session_state["papers"] = papers
    
    return {
        "success": True,
        "query": query,
        "papers": papers[:config.MAX_PAPERS_TO_DISPLAY]
    }

@app.post("/api/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """Transcribe audio file"""
    try:
        # Save uploaded file temporarily
        temp_path = f"/tmp/{file.filename}"
        contents = await file.read()
        with open(temp_path, "wb") as f:
            f.write(contents)
        
        # Transcribe
        whisper_model = get_whisper_model()
        result = whisper_model.transcribe(temp_path, language="en")
        text = result["text"].strip()
        
        # Clean up
        os.remove(temp_path)
        
        return {
            "success": True,
            "text": text
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/select-papers")
async def select_papers(paper_ids: List[str]):
    """Select papers for analysis and comparison"""
    try:
        if not paper_ids or len(paper_ids) == 0:
            raise HTTPException(status_code=400, detail="Select at least one paper")
        
        if len(paper_ids) > 3:
            raise HTTPException(status_code=400, detail="Maximum 3 papers can be selected")
        
        # Find selected papers from search results
        selected = {}
        for paper_id in paper_ids:
            paper = next((p for p in session_state["papers"] if p['id'] == paper_id), None)
            if paper:
                selected[paper_id] = paper
        
        if not selected:
            raise HTTPException(status_code=404, detail="Papers not found")
        
        # Download and build RAG indices
        session_state["selected_papers"] = {}
        
        for paper_id, paper in selected.items():
            try:
                # Try to download PDF first
                content = paper_retriever.download_paper_pdf(paper.get('pdf_url'))
                if not content:
                    # Fallback to abstract
                    content = paper['summary']
                
                # Build RAG index
                embedding_model = get_embedding_model()
                rag_system = RAGSystem(embedding_model)
                
                if rag_system.build_index(content, paper):
                    session_state["selected_papers"][paper_id] = {
                        "rag_system": rag_system,
                        "paper_info": paper,
                        "content": content
                    }
            except Exception as e:
                print(f"Error processing paper {paper_id}: {str(e)}")
        
        if not session_state["selected_papers"]:
            raise HTTPException(status_code=500, detail="Failed to process papers")
        
        return {
            "success": True,
            "selected_count": len(session_state["selected_papers"]),
            "papers": [
                {
                    "id": paper_id,
                    "title": data["paper_info"]["title"],
                    "authors": data["paper_info"]["authors"][:3]
                }
                for paper_id, data in session_state["selected_papers"].items()
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ask-question")
async def ask_question(paper_id: str, question: str):
    """Ask question about selected paper"""
    try:
        if not paper_id or not question.strip():
            raise HTTPException(status_code=400, detail="Paper ID and question required")
        
        if paper_id not in session_state["selected_papers"]:
            raise HTTPException(status_code=404, detail="Paper not selected")
        
        rag_data = session_state["selected_papers"][paper_id]
        rag_system = rag_data["rag_system"]
        
        # Retrieve relevant chunks
        relevant_chunks = rag_system.retrieve_relevant_chunks(question, top_k=config.MAX_CHUNKS_FOR_CONTEXT)
        
        if not relevant_chunks:
            return {
                "success": True,
                "paper_id": paper_id,
                "question": question,
                "answer": "Could not find relevant information in the paper.",
                "sources": []
            }
        
        # Combine chunks for context
        context = "\n\n".join([chunk for chunk, _ in relevant_chunks])
        
        # Generate answer
        qa_tokenizer, qa_model = get_qa_model()
        qa_system = QuestionAnswerer(qa_model, qa_tokenizer)
        answer = qa_system.generate_answer(question, context, simplify=True)
        
        # Extract sources
        sources = [chunk[:150] + "..." for chunk, _ in relevant_chunks]
        
        # Store in history
        session_state["session_history"].append({
            "paper_id": paper_id,
            "question": question,
            "answer": answer,
            "timestamp": datetime.now().isoformat()
        })
        
        return {
            "success": True,
            "paper_id": paper_id,
            "question": question,
            "answer": answer,
            "sources": sources
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/compare-papers")
async def compare_papers():
    """Compare selected papers"""
    try:
        if not session_state["selected_papers"]:
            raise HTTPException(status_code=400, detail="No papers selected")
        
        comparison = {}
        for paper_id, data in session_state["selected_papers"].items():
            paper = data["paper_info"]
            comparison[paper_id] = {
                "title": paper["title"],
                "authors": ", ".join(paper["authors"][:3]),
                "published": paper["published"],
                "year": paper["year"],
                "categories": ", ".join(paper["categories"][:3]),
                "summary": paper["summary"][:300] + "..."
            }
        
        return {
            "success": True,
            "comparison": comparison
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "PaperTalkAI"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

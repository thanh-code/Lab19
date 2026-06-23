import json
import time
from typing import List, Dict, Any, Tuple
from pathlib import Path
from pydantic import BaseModel, Field
from openai import OpenAI
from src.config import OPENAI_API_KEY, LLM_MODEL, CHUNK_SIZE, CHUNK_OVERLAP

# Initialize OpenAI client
client = OpenAI(api_key=OPENAI_API_KEY)

class Triple(BaseModel):
    subject: str = Field(description="The source node entity (e.g., 'OpenAI', 'Sam Altman'). Use canonical, clean, and concise naming. Capitalize names properly.")
    relation: str = Field(description="The relationship between subject and object (e.g., 'FOUNDED_BY', 'PARTNERED_WITH', 'HEADQUARTERED_IN', 'DEVELOPED', 'RELEASED'). Use UPPERCASE_WITH_UNDERSCORES.")
    object: str = Field(description="The target node entity or attribute value (e.g., 'Elon Musk', '2015', 'San Francisco'). Use canonical, clean, and concise naming.")

class ExtractionResult(BaseModel):
    triples: List[Triple]

# Global statistics tracker
stats = {
    "indexing_prompt_tokens": 0,
    "indexing_completion_tokens": 0,
    "indexing_time_seconds": 0.0,
    "indexing_calls": 0
}

def get_stats() -> Dict[str, Any]:
    return stats

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into chunks of chunk_size with overlap.
    """
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
        if start >= len(text) or (chunk_size - overlap) <= 0:
            break
    return chunks

def parse_document_file(file_path: Path) -> Tuple[Dict[str, str], str]:
    """
    Parse a document from the dataset. Returns metadata (Query, Title, Link, Snippet) and the body text.
    """
    metadata = {}
    body_text = ""
    
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        
        in_full_content = False
        full_content_lines = []
        
        for line in lines:
            line_str = line.strip()
            if not line_str:
                continue
            
            # Parse header fields before "Full Content:"
            if not in_full_content:
                if line_str.startswith("Query:"):
                    metadata["query"] = line_str[len("Query:"):].strip()
                elif line_str.startswith("Title:"):
                    metadata["title"] = line_str[len("Title:"):].strip()
                elif line_str.startswith("Link:"):
                    metadata["link"] = line_str[len("Link:"):].strip()
                elif line_str.startswith("Snippet:"):
                    metadata["snippet"] = line_str[len("Snippet:"):].strip()
                elif line_str.startswith("Full Content:"):
                    in_full_content = True
            else:
                full_content_lines.append(line)
        
        if in_full_content:
            body_text = "".join(full_content_lines).strip()
        else:
            # Fallback if there is no explicit "Full Content:" section
            body_text = metadata.get("snippet", "") + "\n" + "".join(lines).strip()
            
    except Exception as e:
        print(f"[ERROR] Failed to parse file {file_path}: {e}")
        
    return metadata, body_text

def extract_triples_from_chunk(chunk: str, context_metadata: Dict[str, str] = None) -> List[Dict[str, str]]:
    """
    Call OpenAI API to extract entity-relationship triples from a text chunk.
    """
    global stats
    
    context_str = ""
    if context_metadata:
        context_str = f"Context (Title: {context_metadata.get('title', 'Unknown')}, Query context: {context_metadata.get('query', 'Unknown')})\n"
        
    system_prompt = (
        "You are an expert knowledge graph extractor. Your job is to extract high-quality entity-relation-entity triples "
        "from the provided text. Focus on tech companies, founders, key executives, partnerships, products, investments, locations, dates, "
        "and market metrics.\n\n"
        "Guidelines:\n"
        "1. Subject and Object must be clear, concise, and canonicalized entity names (e.g., 'Google' instead of 'the search engine giant').\n"
        "2. Relations must be in UPPERCASE_WITH_UNDERSCORES (e.g., 'FOUNDED_BY', 'ACQUIRED', 'PARTNERED_WITH', 'LAUNCHED', 'VALUED_AT').\n"
        "3. Only extract facts explicitly supported by the text. Do not make up information.\n"
        "4. Standardize dates to YYYY or YYYY-MM-DD if possible."
    )
    
    user_prompt = f"{context_str}Text Chunk to extract from:\n\"\"\"\n{chunk}\n\"\"\""
    
    start_time = time.time()
    try:
        response = client.beta.chat.completions.parse(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format=ExtractionResult
        )
        
        # Track statistics
        elapsed = time.time() - start_time
        usage = response.usage
        stats["indexing_prompt_tokens"] += usage.prompt_tokens
        stats["indexing_completion_tokens"] += usage.completion_tokens
        stats["indexing_time_seconds"] += elapsed
        stats["indexing_calls"] += 1
        
        result = response.choices[0].message.parsed
        return [{"subject": t.subject, "relation": t.relation, "object": t.object} for t in result.triples]
        
    except Exception as e:
        print(f"[WARNING] API call failed during extraction: {e}")
        return []

def extract_document_triples(file_path: Path) -> List[Dict[str, str]]:
    """
    Process a single document file: parse metadata/body, chunk, and extract triples.
    """
    metadata, body_text = parse_document_file(file_path)
    if not body_text:
        return []
        
    chunks = chunk_text(body_text)
    doc_triples = []
    
    # Avoid overloading API and keep it fast/cost-effective
    # For very large files, limit chunks to first 5 chunks (or about 5000 chars)
    # This prevents doc_50.txt (3.3MB) from blowing up the token budget.
    chunk_limit = 5 if len(chunks) > 5 else len(chunks)
    if len(chunks) > 5:
        print(f"  [INFO] File {file_path.name} is large ({len(chunks)} chunks). Limiting to first {chunk_limit} chunks for cost safety.")
        
    for i in range(chunk_limit):
        chunk = chunks[i]
        triples = extract_triples_from_chunk(chunk, metadata)
        # Add metadata source context to triples
        for t in triples:
            t["source_file"] = file_path.name
        doc_triples.extend(triples)
        
    return doc_triples

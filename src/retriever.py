import json
import time
import difflib
import numpy as np
from typing import List, Dict, Any, Tuple, Set
from pathlib import Path
from openai import OpenAI
from pydantic import BaseModel, Field
import networkx as nx

from src.config import OPENAI_API_KEY, LLM_MODEL, EMBEDDING_MODEL, DATA_DIR, OUTPUT_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from src.extractor import parse_document_file, chunk_text

client = OpenAI(api_key=OPENAI_API_KEY)

# Cost constants
COST_GPT4O_MINI_INPUT = 0.15 / 1_000_000
COST_GPT4O_MINI_OUTPUT = 0.60 / 1_000_000
COST_EMBEDDING_INPUT = 0.0

_local_model = None

def _get_local_model():
    global _local_model
    if _local_model is None:
        print("[INFO] Initializing local embedding model 'dangvantuan/vietnamese-embedding'...")
        from sentence_transformers import SentenceTransformer
        _local_model = SentenceTransformer('dangvantuan/vietnamese-embedding')
        _local_model.max_seq_length = 256
    return _local_model

# Embedding Cache Path
EMBEDDINGS_CACHE_PATH = OUTPUT_DIR / "chunk_embeddings.json"

class QueryEntities(BaseModel):
    entities: List[str] = Field(description="List of key entities extracted from the query (e.g., 'Google', 'Sam Altman', 'Tesla'). Avoid general words.")

class RAGResult:
    def __init__(self, answer: str, context: str, prompt_tokens: int, completion_tokens: int, latency: float, cost: float):
        self.answer = answer
        self.context = context
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.latency = latency
        self.cost = cost

class FlatRAGRetriever:
    def __init__(self, limit_files: int = 30):
        self.limit_files = limit_files
        self.chunks_data = [] # List of {"text": str, "source": str, "embedding": List[float]}
        
    def build_index(self):
        """
        Reads files, chunks them, computes or loads embeddings from cache.
        """
        print("[INFO] Building Flat RAG Index...")
        
        # Check cache
        if EMBEDDINGS_CACHE_PATH.exists():
            try:
                with open(EMBEDDINGS_CACHE_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data:
                    self.chunks_data = data
                    print(f"[INFO] Loaded {len(self.chunks_data)} chunk embeddings from cache.")
                    return
            except Exception as e:
                print(f"[WARNING] Failed to load cached embeddings: {e}. Re-indexing...")
                
        # Parse all files
        files = sorted(list(DATA_DIR.glob("*.txt")), key=lambda p: p.name)
        if self.limit_files:
            files = files[:self.limit_files]
            
        print(f"[INFO] Indexing {len(files)} files for Flat RAG...")
        
        all_chunks = []
        for file_path in files:
            metadata, body_text = parse_document_file(file_path)
            if not body_text:
                continue
                
            chunks = chunk_text(body_text)
            # Limit chunks per file to save tokens/cost
            chunk_limit = min(len(chunks), 5)
            for i in range(chunk_limit):
                all_chunks.append({
                    "text": chunks[i],
                    "source": file_path.name
                })
                
        if not all_chunks:
            print("[WARNING] No chunks extracted.")
            return
            
        # Get embeddings locally
        print(f"[INFO] Generating local embeddings for {len(all_chunks)} chunks using 'dangvantuan/vietnamese-embedding'...")
        try:
            model = _get_local_model()
            texts = [c["text"] for c in all_chunks]
            embeddings = model.encode(texts, show_progress_bar=True)
            for idx, emb in enumerate(embeddings):
                all_chunks[idx]["embedding"] = emb.tolist()
        except Exception as e:
            print(f"[ERROR] Failed to generate local embeddings: {e}")
            
        # Filter out chunks that failed to embed
        self.chunks_data = [c for c in all_chunks if "embedding" in c]
        
        # Save cache
        try:
            with open(EMBEDDINGS_CACHE_PATH, "w", encoding="utf-8") as f:
                json.dump(self.chunks_data, f, ensure_ascii=False)
            print(f"[INFO] Saved {len(self.chunks_data)} chunk embeddings to cache.")
        except Exception as e:
            print(f"[WARNING] Failed to write cache: {e}")

    def query(self, user_query: str, k: int = 3) -> RAGResult:
        """
        Embeds user query, performs vector search, and generates answer.
        """
        start_time = time.time()
        
        if not self.chunks_data:
            return RAGResult("No index built.", "", 0, 0, 0.0, 0.0)
            
        # 1. Embed query locally
        try:
            model = _get_local_model()
            query_emb = model.encode([user_query])[0]
        except Exception as e:
            print(f"[ERROR] Failed to embed query locally: {e}")
            return RAGResult("Failed to embed query.", "", 0, 0, 0.0, 0.0)
        emb_tokens = 0
        emb_cost = 0.0
        
        # 2. Compute Cosine Similarity
        similarities = []
        for chunk in self.chunks_data:
            chunk_emb = np.array(chunk["embedding"])
            # Cosine similarity
            sim = np.dot(query_emb, chunk_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(chunk_emb))
            similarities.append(sim)
            
        # 3. Retrieve top K chunks
        top_indices = np.argsort(similarities)[::-1][:k]
        retrieved_chunks = [self.chunks_data[idx] for idx in top_indices]
        
        # 4. Textualize context
        context_parts = []
        for idx, chunk in enumerate(retrieved_chunks):
            context_parts.append(f"Document chunk {idx+1} (Source: {chunk['source']}):\n{chunk['text']}")
        context = "\n\n".join(context_parts)
        
        # 5. Call LLM
        system_prompt = (
            "You are a helpful assistant. Answer the user query based ONLY on the provided context. "
            "If the answer cannot be found in the context, say 'I cannot find the answer in the provided documents.' "
            "Do not hallucinate."
        )
        
        user_prompt = f"Context:\n{context}\n\nQuery: {user_query}"
        
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )
        
        elapsed = time.time() - start_time
        usage = response.usage
        
        llm_cost = (usage.prompt_tokens * COST_GPT4O_MINI_INPUT) + (usage.completion_tokens * COST_GPT4O_MINI_OUTPUT)
        total_cost = emb_cost + llm_cost
        
        return RAGResult(
            answer=response.choices[0].message.content,
            context=context,
            prompt_tokens=usage.prompt_tokens + emb_tokens,
            completion_tokens=usage.completion_tokens,
            latency=elapsed,
            cost=total_cost
        )


class GraphRAGRetriever:
    def __init__(self, graph: nx.DiGraph):
        self.graph = graph
        
    def extract_entities_from_query(self, query: str) -> Tuple[List[str], int, int, float]:
        """
        Extracts key entity names from the query using the LLM.
        """
        start = time.time()
        system_prompt = (
            "You are a linguistic analyzer. Identify all potential node/entity names "
            "mentioned in the query (e.g. company names, products, dates, people, locations). "
            "Output them as a list of canonical names. Focus on proper nouns."
        )
        
        try:
            response = client.beta.chat.completions.parse(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Query: \"{query}\""}
                ],
                response_format=QueryEntities
            )
            elapsed = time.time() - start
            usage = response.usage
            return response.choices[0].message.parsed.entities, usage.prompt_tokens, usage.completion_tokens, elapsed
        except Exception as e:
            print(f"[WARNING] Entity extraction failed: {e}")
            return [], 0, 0, 0.0

    def match_entities_to_nodes(self, extracted: List[str], threshold: float = 0.7) -> List[str]:
        """
        Matches extracted entities with actual node names in the graph.
        Uses string similarity to capture typos or abbreviations.
        """
        matched_nodes = []
        graph_nodes = list(self.graph.nodes)
        
        for ent in extracted:
            ent_clean = ent.strip().lower()
            # Exact case-insensitive match
            found = False
            for node in graph_nodes:
                if ent_clean == node.lower():
                    matched_nodes.append(node)
                    found = True
                    break
            if found:
                continue
                
            # Fuzzy match
            matches = difflib.get_close_matches(ent, graph_nodes, n=1, cutoff=threshold)
            if matches:
                matched_nodes.append(matches[0])
                
        return list(set(matched_nodes))

    def get_2_hop_subgraph_triples(self, start_nodes: List[str]) -> List[Tuple[str, str, str]]:
        """
        Retrieves triples inside a 2-hop BFS neighborhood of start_nodes in the directed graph.
        """
        visited_nodes = set(start_nodes)
        triples = []
        
        # 1-hop traversal
        queue_1hop = []
        for node in start_nodes:
            if not self.graph.has_node(node):
                continue
            # Directed: we look at both outgoing edges (successors) and incoming edges (predecessors)
            # to make the context richer!
            for successor in self.graph.successors(node):
                edge_data = self.graph[node][successor]
                for rel in edge_data.get("relations", ["RELATED_TO"]):
                    triples.append((node, rel, successor))
                if successor not in visited_nodes:
                    visited_nodes.add(successor)
                    queue_1hop.append(successor)
                    
            for predecessor in self.graph.predecessors(node):
                edge_data = self.graph[predecessor][node]
                for rel in edge_data.get("relations", ["RELATED_TO"]):
                    triples.append((predecessor, rel, node))
                if predecessor not in visited_nodes:
                    visited_nodes.add(predecessor)
                    queue_1hop.append(predecessor)
                    
        # 2-hop traversal
        for node in queue_1hop:
            for successor in self.graph.successors(node):
                edge_data = self.graph[node][successor]
                for rel in edge_data.get("relations", ["RELATED_TO"]):
                    triples.append((node, rel, successor))
                if successor not in visited_nodes:
                    visited_nodes.add(successor)
                    
            for predecessor in self.graph.predecessors(node):
                edge_data = self.graph[predecessor][node]
                for rel in edge_data.get("relations", ["RELATED_TO"]):
                    triples.append((predecessor, rel, node))
                if predecessor not in visited_nodes:
                    visited_nodes.add(predecessor)
                    
        # Remove duplicate triples
        return list(set(triples))

    def textualize_triples(self, triples: List[Tuple[str, str, str]]) -> str:
        """
        Converts the list of triples into a readable narrative format.
        """
        if not triples:
            return "No knowledge graph connections found."
            
        sentences = []
        for sub, rel, obj in sorted(triples):
            # Format relation to a nicer sentence
            clean_rel = rel.replace("_", " ").lower()
            sentences.append(f"- Entity '{sub}' is {clean_rel} '{obj}'.")
            
        return "\n".join(sentences)

    def query(self, user_query: str) -> RAGResult:
        """
        Runs the complete GraphRAG pipeline: Entity extraction -> Matching -> 2-hop BFS -> Textualization -> Generation.
        """
        start_time = time.time()
        
        # 1. Entity Extraction
        extracted_entities, ext_p_tokens, ext_c_tokens, ext_lat = self.extract_entities_from_query(user_query)
        ext_cost = (ext_p_tokens * COST_GPT4O_MINI_INPUT) + (ext_c_tokens * COST_GPT4O_MINI_OUTPUT)
        
        # 2. Match entities in Graph
        matched_nodes = self.match_entities_to_nodes(extracted_entities)
        
        # 3. Retrieve triples (2-hop BFS)
        triples = self.get_2_hop_subgraph_triples(matched_nodes)
        
        # 4. Textualize graph
        context = self.textualize_triples(triples)
        
        # 5. Call LLM to Answer
        system_prompt = (
            "You are a helpful assistant. Answer the user query based ONLY on the provided structured facts from the knowledge graph. "
            "If the answer cannot be found in the facts, say 'I cannot find the answer in the provided knowledge graph.' "
            "Do not hallucinate."
        )
        
        user_prompt = (
            f"Knowledge Graph Facts:\n{context}\n\n"
            f"Query: {user_query}"
        )
        
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        )
        
        elapsed = time.time() - start_time
        usage = response.usage
        
        gen_cost = (usage.prompt_tokens * COST_GPT4O_MINI_INPUT) + (usage.completion_tokens * COST_GPT4O_MINI_OUTPUT)
        total_cost = ext_cost + gen_cost
        
        return RAGResult(
            answer=response.choices[0].message.content,
            context=context,
            prompt_tokens=ext_p_tokens + usage.prompt_tokens,
            completion_tokens=ext_c_tokens + usage.completion_tokens,
            latency=elapsed,
            cost=total_cost
        )

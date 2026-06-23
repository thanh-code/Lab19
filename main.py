import argparse
import sys
from pathlib import Path
from src.config import validate_config, MAX_INDEX_FILES, DATA_DIR, GRAPH_JSON_PATH
from src.extractor import extract_document_triples, get_stats
from src.graph_builder import GraphBuilder
from src.visualizer import visualize_graph
from src.retriever import FlatRAGRetriever, GraphRAGRetriever
from src.evaluator import run_benchmark, print_summary_statistics

# Cost constants
COST_GPT4O_MINI_INPUT = 0.15 / 1_000_000
COST_GPT4O_MINI_OUTPUT = 0.60 / 1_000_000

def run_indexing(limit_files: int):
    """
    Run indexing: read files, call LLM to extract triples, build graph, and save.
    """
    if not validate_config():
        sys.exit(1)
        
    builder = GraphBuilder()
    
    files = sorted(list(DATA_DIR.glob("*.txt")), key=lambda p: p.name)
    if not files:
        print(f"[ERROR] No txt files found in {DATA_DIR}. Please check the dataset directory.")
        return
        
    if limit_files:
        files = files[:limit_files]
        print(f"[INFO] Indexing limit set to {limit_files} files.")
    elif MAX_INDEX_FILES:
        files = files[:MAX_INDEX_FILES]
        print(f"[INFO] Using default configuration limit: {MAX_INDEX_FILES} files.")
    else:
        print(f"[INFO] Indexing all {len(files)} files in dataset.")
        
    print(f"[INFO] Starting indexing for {len(files)} files...")
    
    for idx, file_path in enumerate(files):
        print(f"[{idx+1}/{len(files)}] Extracting from {file_path.name}...")
        triples = extract_document_triples(file_path)
        print(f"  Extracted {len(triples)} triples.")
        builder.add_triples(triples)
        
    # Save graph & Cypher script
    builder.save_to_json()
    builder.generate_cypher_script()
    
    # Print stats
    stats = get_stats()
    prompt_tokens = stats["indexing_prompt_tokens"]
    comp_tokens = stats["indexing_completion_tokens"]
    cost = (prompt_tokens * COST_GPT4O_MINI_INPUT) + (comp_tokens * COST_GPT4O_MINI_OUTPUT)
    
    print("\n" + "="*40)
    print("         INDEXING COMPLETE")
    print("="*40)
    print(f"Total LLM Calls:      {stats['indexing_calls']}")
    print(f"Total Prompt Tokens:  {prompt_tokens}")
    print(f"Total Compl. Tokens:  {comp_tokens}")
    print(f"Total Running Time:   {stats['indexing_time_seconds']:.2f} s")
    print(f"Estimated Cost:       ${cost:.4f}")
    print("="*40 + "\n")

def run_visualization():
    """
    Load the graph JSON and generate the graph visualization image.
    """
    builder = GraphBuilder()
    if not builder.load_from_json():
        print("[ERROR] Could not load graph JSON. Have you run the 'index' command first?")
        sys.exit(1)
        
    visualize_graph(builder.graph)

def run_query(query_text: str, limit_files: int):
    """
    Run a single query on both Flat RAG and GraphRAG for comparison.
    """
    if not validate_config():
        sys.exit(1)
        
    # 1. Load Graph & Setup GraphRAG
    builder = GraphBuilder()
    if not builder.load_from_json():
        print("[ERROR] Could not load graph JSON. Running indexing first...")
        run_indexing(limit_files)
        builder.load_from_json()
        
    graph_rag = GraphRAGRetriever(builder.graph)
    
    # 2. Setup Flat RAG
    flat_rag = FlatRAGRetriever(limit_files=limit_files)
    flat_rag.build_index()
    
    # 3. Execute Flat RAG
    print("\n" + "-"*50)
    print("         RUNNING FLAT RAG...")
    print("-"*50)
    flat_res = flat_rag.query(query_text)
    print(f"CONTEXT RETRIEVED:\n{flat_res.context}\n")
    print(f"ANSWER:\n{flat_res.answer}\n")
    print(f"METRICS: Latency = {flat_res.latency:.3f}s | Tokens = {flat_res.prompt_tokens}p / {flat_res.completion_tokens}c | Cost = ${flat_res.cost:.6f}")
    
    # 4. Execute GraphRAG
    print("\n" + "-"*50)
    print("         RUNNING GRAPHRAG...")
    print("-"*50)
    graph_res = graph_rag.query(query_text)
    print(f"FACTS RETRIEVED:\n{graph_res.context}\n")
    print(f"ANSWER:\n{graph_res.answer}\n")
    print(f"METRICS: Latency = {graph_res.latency:.3f}s | Tokens = {graph_res.prompt_tokens}p / {graph_res.completion_tokens}c | Cost = ${graph_res.cost:.6f}")
    print("-"*50 + "\n")

def run_evaluation(limit_files: int, limit_questions: int):
    """
    Run the 20 questions benchmark suite and output comparison results.
    """
    if not validate_config():
        sys.exit(1)
        
    # 1. Load Graph & Setup GraphRAG
    builder = GraphBuilder()
    if not builder.load_from_json():
        print("[ERROR] Could not load graph JSON. Running indexing first...")
        run_indexing(limit_files)
        builder.load_from_json()
        
    graph_rag = GraphRAGRetriever(builder.graph)
    
    # 2. Setup Flat RAG
    flat_rag = FlatRAGRetriever(limit_files=limit_files)
    flat_rag.build_index()
    
    # 3. Run Benchmark
    results = run_benchmark(flat_rag, graph_rag, limit_questions)
    print_summary_statistics(results)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GraphRAG Pipeline Orchestrator")
    subparsers = parser.add_subparsers(dest="command", help="Commands to run")
    
    # Index Subparser
    parser_index = subparsers.add_parser("index", help="Index dataset into knowledge graph")
    parser_index.add_argument("--limit-files", type=int, default=None, help="Limit the number of files to index")
    
    # Visualize Subparser
    parser_visualize = subparsers.add_parser("visualize", help="Visualize the knowledge graph")
    
    # Query Subparser
    parser_query = subparsers.add_parser("query", help="Query both Flat RAG and GraphRAG")
    parser_query.add_argument("query_text", type=str, help="The question to ask")
    parser_query.add_argument("--limit-files", type=int, default=None, help="Limit index size for Flat RAG")
    
    # Evaluate Subparser
    parser_evaluate = subparsers.add_parser("evaluate", help="Run the 20 benchmark questions comparison")
    parser_evaluate.add_argument("--limit-files", type=int, default=None, help="Limit index size")
    parser_evaluate.add_argument("--limit-questions", type=int, default=None, help="Limit number of questions to evaluate")
    
    args = parser.parse_args()
    
    if args.command == "index":
        run_indexing(args.limit_files)
    elif args.command == "visualize":
        run_visualization()
    elif args.command == "query":
        run_query(args.query_text, args.limit_files)
    elif args.command == "evaluate":
        run_evaluation(args.limit_files, args.limit_questions)
    else:
        parser.print_help()

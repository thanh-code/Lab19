import time
import pandas as pd
from typing import List, Dict, Any
from pathlib import Path
from src.config import EVALUATION_REPORT_PATH
from src.retriever import FlatRAGRetriever, GraphRAGRetriever

BENCHMARK_QUESTIONS = [
    # 1. Direct Lookup
    "Who are the authors of the briefing 'Evaluating electric vehicle market growth across U.S. cities' in September 2021?",
    # 2. Direct Lookup
    "What was the electric share of new vehicle sales in the United States in 2020?",
    # 3. Direct Lookup
    "Who is the lead author of BloombergNEF's Electric Vehicle Outlook 2024?",
    # 4. Direct Lookup
    "Which city is the premium car maker Zeekr based in?",
    # 5. Multi-hop
    "Who are the authors who wrote about passenger vehicles and batteries respectively in the BloombergNEF Electric Vehicle Outlook 2024?",
    # 6. Direct Lookup
    "Which Chinese-linked EV company had a strong US IPO in May 2024?",
    # 7. Direct Lookup
    "Who is the author in charge of charging infrastructure and electricity demand modeling in the EVO Report 2024?",
    # 8. Direct Lookup
    "What was the range of consumer incentives in the top 11 U.S. metropolitan areas for EV uptake in 2020?",
    # 9. Direct Lookup
    "Which author is in charge of research for India and Southeast Asia in the EVO Report 2024?",
    # 10. Aggregation
    "Name all the authors of the EVO Report 2024 who are specialists in batteries.",
    # 11. Multi-hop
    "Who is the lead author of the Electric Vehicle Outlook 2024, and what is their Twitter handle?",
    # 12. Multi-hop
    "What is the name of the organization (ICCT) associated with Peter Slowik and Nic Lutsey's report on EV growth?",
    # 13. Multi-hop
    "What city is the carmaker Zeekr from, and what was its IPO event in the US?",
    # 14. Direct Lookup
    "Who is the author covering metals and mining in the BloombergNEF report?",
    # 15. Multi-hop
    "Who is the specialist for two and three wheelers in the BloombergNEF report and what is their Twitter handle?",
    # 16. Aggregation
    "According to the BloombergNEF report, who are the authors covering modeling and shared mobility?",
    # 17. Multi-hop
    "What is the name of the briefing group or publisher that published the study by Anh Bui, Peter Slowik, and Nic Lutsey?",
    # 18. Aggregation
    "Who are the authors covering oil, charging infrastructure, and batteries in the EVO Report 2024?",
    # 19. Direct Lookup
    "What was the peak year for road transport oil demand according to the BloombergNEF report?",
    # 20. Aggregation / Multi-hop
    "Which authors of the BloombergNEF report have listed Twitter handles, and what are those handles?"
]

def run_benchmark(flat_rag: FlatRAGRetriever, graph_rag: GraphRAGRetriever, limit_questions: int = None) -> List[Dict[str, Any]]:
    """
    Runs the benchmark questions on both Flat RAG and GraphRAG, collects metrics, and returns the results.
    """
    questions = BENCHMARK_QUESTIONS
    if limit_questions:
        questions = questions[:limit_questions]
        
    print(f"[INFO] Running benchmark with {len(questions)} questions...")
    results = []
    
    for idx, q in enumerate(questions):
        print(f"[{idx+1}/{len(questions)}] Query: '{q}'")
        
        # 1. Run Flat RAG
        print("  Running Flat RAG...")
        flat_res = flat_rag.query(q)
        
        # 2. Run Graph RAG
        print("  Running GraphRAG...")
        graph_res = graph_rag.query(q)
        
        # Log to list
        results.append({
            "Question ID": idx + 1,
            "Question": q,
            
            "Flat RAG Answer": flat_res.answer,
            "Flat RAG Latency (s)": flat_res.latency,
            "Flat RAG Prompt Tokens": flat_res.prompt_tokens,
            "Flat RAG Completion Tokens": flat_res.completion_tokens,
            "Flat RAG Total Cost ($)": flat_res.cost,
            
            "GraphRAG Answer": graph_res.answer,
            "GraphRAG Latency (s)": graph_res.latency,
            "GraphRAG Prompt Tokens": graph_res.prompt_tokens,
            "GraphRAG Completion Tokens": graph_res.completion_tokens,
            "GraphRAG Total Cost ($)": graph_res.cost
        })
        
    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv(EVALUATION_REPORT_PATH, index=False)
    print(f"[INFO] Benchmark completed. Results saved to {EVALUATION_REPORT_PATH}")
    
    return results

def print_summary_statistics(results: List[Dict[str, Any]]):
    """
    Computes and prints average metrics for Flat RAG and GraphRAG.
    """
    df = pd.DataFrame(results)
    
    print("\n" + "="*50)
    print("            BENCHMARK SUMMARY STATISTICS")
    print("="*50)
    
    flat_lat = df["Flat RAG Latency (s)"].mean()
    flat_p_tok = df["Flat RAG Prompt Tokens"].mean()
    flat_c_tok = df["Flat RAG Completion Tokens"].mean()
    flat_cost = df["Flat RAG Total Cost ($)"].mean()
    
    graph_lat = df["GraphRAG Latency (s)"].mean()
    graph_p_tok = df["GraphRAG Prompt Tokens"].mean()
    graph_c_tok = df["GraphRAG Completion Tokens"].mean()
    graph_cost = df["GraphRAG Total Cost ($)"].mean()
    
    print(f"Flat RAG Averages:")
    print(f"  Latency:           {flat_lat:.3f} s")
    print(f"  Prompt Tokens:     {flat_p_tok:.1f}")
    print(f"  Completion Tokens: {flat_c_tok:.1f}")
    print(f"  Total Cost:        ${flat_cost:.6f}")
    print()
    print(f"GraphRAG Averages:")
    print(f"  Latency:           {graph_lat:.3f} s")
    print(f"  Prompt Tokens:     {graph_p_tok:.1f}")
    print(f"  Completion Tokens: {graph_c_tok:.1f}")
    print(f"  Total Cost:        ${graph_cost:.6f}")
    print("="*50 + "\n")

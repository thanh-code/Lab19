import matplotlib
matplotlib.use('Agg')  # Non-interactive backend to work in terminal
import matplotlib.pyplot as plt
import networkx as nx
from pathlib import Path
from src.config import IMAGE_PATH

def visualize_graph(graph: nx.DiGraph, output_path: Path = IMAGE_PATH, max_nodes: int = 40):
    """
    Plots the knowledge graph and saves it as an image.
    To ensure the image is clean and legible, we select the top `max_nodes` nodes
    by node degree (most connected) and filter out isolated nodes.
    """
    if len(graph) == 0:
        print("[WARNING] Cannot visualize an empty graph.")
        return
        
    plt.figure(figsize=(14, 10))
    
    # 1. Filter graph to keep it readable
    # Sort nodes by degree and take top max_nodes
    node_degrees = dict(graph.degree())
    sorted_nodes = sorted(node_degrees.items(), key=lambda item: item[1], reverse=True)
    top_nodes = [node for node, deg in sorted_nodes[:max_nodes]]
    
    # Create subgraph
    subgraph = graph.subgraph(top_nodes).copy()
    
    # Remove isolated nodes in subgraph
    isolated = list(nx.isolates(subgraph))
    subgraph.remove_nodes_from(isolated)
    
    if len(subgraph) == 0:
        # Fallback: just take first few nodes from the original graph
        first_nodes = list(graph.nodes)[:min(len(graph), max_nodes)]
        subgraph = graph.subgraph(first_nodes).copy()
        
    # 2. Setup layout
    pos = nx.spring_layout(subgraph, k=1.8 / (len(subgraph) ** 0.5), seed=42)
    
    # 3. Draw Nodes
    nx.draw_networkx_nodes(
        subgraph, pos,
        node_color="#2b5c8f",
        node_size=800,
        alpha=0.9,
        edgecolors="#ffffff",
        linewidths=1.5
    )
    
    # 4. Draw Edges (with arrows)
    nx.draw_networkx_edges(
        subgraph, pos,
        edge_color="#888888",
        width=1.2,
        arrowsize=12,
        arrowstyle="-|>",
        connectionstyle="arc3,rad=0.1" # slight curve to separate reciprocal relations
    )
    
    # 5. Draw Node Labels
    nx.draw_networkx_labels(
        subgraph, pos,
        font_size=9,
        font_weight="bold",
        font_color="#333333",
        verticalalignment="bottom",
        labels={n: n.replace("$", "USD ").replace("_", " ") for n in subgraph.nodes}
    )
    
    # 6. Draw Edge Labels (Relations)
    # We display only the first relation if there are multiple
    edge_labels = {}
    for u, v, data in subgraph.edges(data=True):
        rels = data.get("relations", [])
        if rels:
            edge_labels[(u, v)] = rels[0].replace("$", "USD ").replace("_", " ")
            
    nx.draw_networkx_edge_labels(
        subgraph, pos,
        edge_labels=edge_labels,
        font_size=7,
        font_color="#d35400",
        alpha=0.8,
        label_pos=0.5
    )
    
    plt.title(f"Tech Company Knowledge Graph (Sub-graph of top {len(subgraph)} entities)", fontsize=14, fontweight="bold", pad=20)
    plt.axis("off")
    plt.tight_layout()
    
    # Save visualization
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[INFO] Saved graph visualization image to {output_path}")

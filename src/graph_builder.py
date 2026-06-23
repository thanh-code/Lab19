import json
import difflib
from typing import List, Dict, Any, Set
from pathlib import Path
import networkx as nx
from src.config import GRAPH_JSON_PATH, GRAPH_CYPHER_PATH

class GraphBuilder:
    def __init__(self):
        # We use a Directed Graph (DiGraph)
        self.graph = nx.DiGraph()
        
    def canonicalize_name(self, name: str, threshold: float = 0.85) -> str:
        """
        Deduplicates node names based on case-insensitive matches, common suffix stripping,
        and SequenceMatcher string similarity.
        """
        if not name:
            return "Unknown"
            
        name = name.strip()
        if not name:
            return "Unknown"
            
        # Clean suffixes for comparison
        def clean_suffix(s: str) -> str:
            for suffix in [" Inc.", " Corp.", " Ltd.", " Co.", " Corporation", " Incorporated"]:
                if s.endswith(suffix):
                    s = s[:-len(suffix)]
            return s.strip()
            
        clean_new = clean_suffix(name)
        existing_nodes = list(self.graph.nodes)
        
        # 1. Exact case-insensitive match
        for node in existing_nodes:
            if clean_new.lower() == clean_suffix(node).lower():
                return node
                
        # 2. String similarity match (using difflib)
        for node in existing_nodes:
            ratio = difflib.SequenceMatcher(None, clean_new.lower(), clean_suffix(node).lower()).ratio()
            if ratio >= threshold:
                return node
                
        return name

    def add_triples(self, triples: List[Dict[str, str]], deduplicate: bool = True):
        """
        Adds multiple triples to the graph, performing node deduplication.
        """
        for t in triples:
            sub = t["subject"]
            rel = t["relation"]
            obj = t["object"]
            source = t.get("source_file", "unknown")
            
            if deduplicate:
                sub = self.canonicalize_name(sub)
                obj = self.canonicalize_name(obj)
                
            # Avoid self-loops where subject == object
            if sub == obj:
                continue
                
            # Add nodes if they don't exist
            if not self.graph.has_node(sub):
                self.graph.add_node(sub, type="Entity")
            if not self.graph.has_node(obj):
                self.graph.add_node(obj, type="Entity")
                
            # Add or update edge
            # Since DiGraph allows one directed edge between nodes, we store multiple relations as a list
            if self.graph.has_edge(sub, obj):
                edge_data = self.graph[sub][obj]
                relations = edge_data.get("relations", [])
                sources = edge_data.get("sources", [])
                
                if rel not in relations:
                    relations.append(rel)
                if source not in sources:
                    sources.append(source)
                    
                self.graph[sub][obj]["relations"] = relations
                self.graph[sub][obj]["sources"] = sources
            else:
                self.graph.add_edge(sub, obj, relations=[rel], sources=[source])

    def save_to_json(self, file_path: Path = GRAPH_JSON_PATH):
        """
        Serializes the NetworkX graph to a custom JSON structure.
        """
        nodes = []
        for node, attrs in self.graph.nodes(data=True):
            nodes.append({
                "id": node,
                "type": attrs.get("type", "Entity")
            })
            
        edges = []
        for u, v, attrs in self.graph.edges(data=True):
            edges.append({
                "source": u,
                "target": v,
                "relations": attrs.get("relations", []),
                "sources": attrs.get("sources", [])
            })
            
        graph_dict = {
            "nodes": nodes,
            "edges": edges
        }
        
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(graph_dict, f, indent=2, ensure_ascii=False)
        print(f"[INFO] Saved graph with {len(nodes)} nodes and {len(edges)} edges to {file_path}")

    def load_from_json(self, file_path: Path = GRAPH_JSON_PATH) -> bool:
        """
        Reconstructs the NetworkX graph from a serialized JSON file.
        """
        if not file_path.exists():
            print(f"[WARNING] Graph JSON file {file_path} does not exist.")
            return False
            
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                graph_dict = json.load(f)
                
            self.graph.clear()
            
            for node_data in graph_dict.get("nodes", []):
                self.graph.add_node(node_data["id"], type=node_data.get("type", "Entity"))
                
            for edge_data in graph_dict.get("edges", []):
                self.graph.add_edge(
                    edge_data["source"],
                    edge_data["target"],
                    relations=edge_data.get("relations", []),
                    sources=edge_data.get("sources", [])
                )
                
            print(f"[INFO] Loaded graph with {len(self.graph.nodes)} nodes and {len(self.graph.edges)} edges from {file_path}")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to load graph: {e}")
            return False

    def generate_cypher_script(self, file_path: Path = GRAPH_CYPHER_PATH):
        """
        Generates Cypher statements to import the knowledge graph into Neo4j.
        """
        statements = []
        statements.append("// Neo4j Cypher Import Script")
        statements.append("// Clear existing database")
        statements.append("MATCH (n) DETACH DELETE n;")
        statements.append("")
        
        # 1. Create nodes
        statements.append("// 1. Create Nodes")
        for node in self.graph.nodes:
            # Escape single quotes in node names
            safe_node = node.replace("'", "\\'")
            statements.append(f"CREATE (:`Entity` {{name: '{safe_node}'}});")
        statements.append("")
        
        # 2. Create relationships
        statements.append("// 2. Create Relationships")
        for u, v, attrs in self.graph.edges(data=True):
            safe_u = u.replace("'", "\\'")
            safe_v = v.replace("'", "\\'")
            relations = attrs.get("relations", ["RELATED_TO"])
            for rel in relations:
                statements.append(
                    f"MATCH (s:`Entity` {{name: '{safe_u}'}}), (o:`Entity` {{name: '{safe_v}'}}) "
                    f"CREATE (s)-[:`{rel}`]->(o);"
                )
                
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("\n".join(statements))
        print(f"[INFO] Saved Neo4j Cypher import script to {file_path}")

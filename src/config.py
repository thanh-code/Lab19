import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Model parameters
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# Directory paths
DATA_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

GRAPH_JSON_PATH = OUTPUT_DIR / "knowledge_graph.json"
GRAPH_CYPHER_PATH = OUTPUT_DIR / "neo4j_import.cypher"
IMAGE_PATH = BASE_DIR / "knowledge_graph.png"
EVALUATION_REPORT_PATH = BASE_DIR / "evaluation_results.csv"

# Indexing limits & chunk parameters
max_index_files_str = os.getenv("MAX_INDEX_FILES", "30")
if not max_index_files_str or max_index_files_str == "-1":
    MAX_INDEX_FILES = None
else:
    try:
        MAX_INDEX_FILES = int(max_index_files_str)
    except ValueError:
        MAX_INDEX_FILES = 30

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

def validate_config():
    if not OPENAI_API_KEY:
        print("[WARNING] OPENAI_API_KEY is not set. Please set it in your .env file.")
        return False
    return True

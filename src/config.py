"""Central configuration for the Vietnamese Legal RAG system."""

import os
from pathlib import Path

ROOT = Path(__file__).parent.parent

# ── Paths ──────────────────────────────────────────
DATASET_DIR = ROOT / "dataset"
METADATA_PATH = DATASET_DIR / "metadata.parquet"
CONTENT_PATH = DATASET_DIR / "content.parquet"
CACHE_DIR = ROOT / "cache"
EMBEDDINGS_DIR = CACHE_DIR / "embeddings"
INDICES_DIR = CACHE_DIR / "indices"
GRAPH_DIR = CACHE_DIR / "graph"
EVAL_DIR = CACHE_DIR / "evaluation"
CHUNKS_PATH = CACHE_DIR / "chunks.parquet"

for d in [EMBEDDINGS_DIR, INDICES_DIR, GRAPH_DIR, EVAL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Chunking ───────────────────────────────────────
CHUNK_STRATEGY = "article"          # article | clause | hybrid
CHUNK_MIN_CHARS = 128               # skip chunks shorter than this
CHUNK_MAX_CHARS = 4096              # fallback to sliding window above this
CLAUSE_MAX_CHARS = 2048             # split article into clauses if longer
SLIDING_WINDOW_SIZE = 512           # tokens for non-structured docs
SLIDING_WINDOW_OVERLAP = 64

# ── Embedding ──────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # 118MB, fast MPS, Vietnamese support
EMBEDDING_DEVICE = "cpu"             # cpu — MPS segfaults on Apple Silicon
EMBEDDING_BATCH_SIZE = 32           # Small model can batch more
EMBEDDING_MAX_LENGTH = 512
EMBEDDING_DIM = 384
EMBEDDING_DTYPE = "float16"

# ── BM25 ───────────────────────────────────────────
BM25_K1 = 1.5
BM25_B = 0.75

# ── Hybrid Retrieval ───────────────────────────────
HYBRID_ALPHA = 0.7                  # dense weight (0.6-0.8 optimal)
HYBRID_TOP_K_RETRIEVE = 200         # stage-1 candidates
DENSE_TOP_K = 200
SPARSE_TOP_K = 200

# ── Reranking ──────────────────────────────────────
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_TOP_K = 10                   # final output
RERANK_BATCH_SIZE = 16
RERANK_INPUT_TOP_K = 100            # candidates fed to reranker

# ── FAISS ──────────────────────────────────────────
FAISS_INDEX_TYPE = "IVF100,SQ8"
FAISS_NPROBE = 20
FAISS_NLIST = 100

# ── Graph ──────────────────────────────────────────
GRAPH_PATH = GRAPH_DIR / "legal_graph.gpickle"
GRAPH_MAX_TRAVERSAL_DEPTH = 2
GRAPH_EXPAND_CANDIDATES = 20

# ── Evaluation ─────────────────────────────────────
EVAL_METRICS = ["mrr@10", "ndcg@10", "hit_rate@10", "recall@10"]
EVAL_K = 10
GROUND_TRUTH_SAMPLE_SIZE = 10_000   # chunks to sample for synthetic QA
TRAIN_SPLIT = 0.6
VAL_SPLIT = 0.2
TEST_SPLIT = 0.2

# ── Self-RAG ───────────────────────────────────────
SELF_RAG_CONFIDENCE_THRESHOLD = 0.65
SELF_RAG_MAX_REFORMULATIONS = 3

# ── Prompt Cache ───────────────────────────────────
PROMPT_CACHE_MAX_SIZE = 10_000
PROMPT_CACHE_PATH = CACHE_DIR / "prompt_cache.pkl"

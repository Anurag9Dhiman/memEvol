"""
Adaptive Memory Controller for case-based reasoning with compression.
"""
import json
import logging
import math
import time
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from sentence_transformers import SentenceTransformer 
from sklearn.cluster import KMeans 

try:
    import faiss
except ImportError:
    import faiss_cpu as faiss

from .config import Config
from .constants import (
    DEFAULT_PRIORITY_WEIGHT, DEFAULT_RETRIEVAL_MULTIPLIER,
    MIN_CASES_FOR_COMPRESSION, MIN_CLUSTER_SIZE,
    CLUSTER_KMEANS, CLUSTER_HDBSCAN,
    ITEM_TYPE_CASE, ITEM_TYPE_PATTERN,
    DEFAULT_ENTROPY_EPSILON
)
from .memory_item import MemoryItem 

logger = logging.getLogger(__name__)


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Compute softmax with temperature scaling.
    
    Args:
        x: Input array
        temperature: Temperature parameter (higher = more uniform)
        
    Returns:
        Softmax probabilities
    """
    x = x / max(1e-12, temperature)
    e = np.exp(x - np.max(x))
    return e / e.sum()


class AdaptiveMemoryController:
    """
    Adaptive Memory Controller for case-based reasoning.
    
    Manages cases and patterns with compression, priority-based retrieval,
    and entropy regularization.
    """
    
    def __init__(self, cfg: Optional[Config] = None):
        """
        Initialize the memory controller.
        
        Args:
            cfg: Configuration object (uses default if None)
        """
        self.cfg = cfg if cfg is not None else Config()
        
        try:
            self.embed_model = SentenceTransformer(self.cfg.embed_model)
            self.embedding_dim = self.embed_model.get_sentence_embedding_dimension()
            self.faiss_index = faiss.IndexFlatIP(self.embedding_dim)
        except Exception as e:
            logger.error(f"Failed to initialize embedding model: {e}")
            raise
        
        self.cases: Dict[str, MemoryItem] = {}
        self.case_ids: List[str] = []
        self.patterns: Dict[str, MemoryItem] = {}
        self.next_id: int = 0

        logger.info(f"Initialized AMC with embedding dim={self.embedding_dim}")
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed texts using the sentence transformer.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            Normalized embeddings array (float32)
        """
        try:
            embs = self.embed_model.encode(
                texts, 
                convert_to_numpy=True, 
                show_progress_bar=False
            )
            # L2 normalize for cosine similarity
            embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)
            return embs.astype(np.float32)
        except Exception as e:
            logger.error(f"Failed to embed texts: {e}")
            raise
    
    def _new_id(self, prefix: str = "m") -> str:
        """
        Generate a new unique ID.
        
        Args:
            prefix: Prefix for the ID
            
        Returns:
            Unique ID string
        """
        self.next_id += 1
        return f"{prefix}{self.next_id}"
    
    def insert_case(self, context: str, response: str) -> MemoryItem:
        """
        Insert a new case into memory.
        
        Args:
            context: Query/context string
            response: Response/target string
            
        Returns:
            Created MemoryItem
        """
        timestamp = time.time()
        combined_text = f"{context} || {response}"
        emb = self.embed_texts([combined_text])[0]
        
        mid = self._new_id("c")
        item = MemoryItem(mid, context, response, emb, timestamp, ITEM_TYPE_CASE)
        
        self.cases[mid] = item 
        self.faiss_index.add(np.expand_dims(item.embedding, axis=0))
        self.case_ids.append(mid)
        
        return item
    
    def compute_priority(self, item: MemoryItem) -> float:
        """
        Compute priority score for an item.
        
        Priority = λ1*U + λ2*recency + λ3*confidence
        
        Args:
            item: MemoryItem to compute priority for
            
        Returns:
            Priority score
        """
        now = time.time()
        utility = item.utility
        confidence = item.confidence
        recency = math.exp(-self.cfg.decay_alpha * (now - item.last_used))
        
        priority = (
            self.cfg.lambda1 * utility +
            self.cfg.lambda2 * recency +
            self.cfg.lambda3 * confidence
        )
        
        return priority

    def retrieve(
        self, 
        query: str, 
        k: int = 5, 
        return_scores: bool = False, 
        use_priority: bool = True, 
        entropy_lambda: float = 0.0
    ) -> Union[List[MemoryItem], Tuple[List[MemoryItem], List[float]]]:
        """
        Retrieve items with optional priority weighting and entropy regularization.
        
        Args:
            query: Query string
            k: Number of items to retrieve
            return_scores: Whether to return similarity scores
            use_priority: Whether to use priority in scoring
            entropy_lambda: Entropy regularization weight (not fully implemented)
            
        Returns:
            List of items, or (items, scores) tuple if return_scores=True
        """
        if not self.case_ids:
            return [] if not return_scores else ([], [])
        
        # Embed query
        q_emb = self.embed_texts([query])[0]
        
        # Retrieve more candidates than needed for re-ranking
        top_k = min(len(self.case_ids), k * DEFAULT_RETRIEVAL_MULTIPLIER)
        
        try:
            D, I = self.faiss_index.search(np.expand_dims(q_emb, 0), top_k)
        except Exception as e:
            logger.error(f"FAISS search failed: {e}")
            return [] if not return_scores else ([], [])
        
        candidates: List[Tuple[MemoryItem, float, float]] = []
        
        for j, idx in enumerate(I[0]):
            if idx < 0 or idx >= len(self.case_ids):
                continue
            
            try:
                item = self.cases[self.case_ids[idx]]
                similarity = float(D[0][j])
                
                # Combine similarity with priority if enabled
                if use_priority and getattr(self.cfg, 'enable_priority', True):
                    priority = self.compute_priority(item)
                    # Weighted combination
                    score = similarity + DEFAULT_PRIORITY_WEIGHT * priority
                else:
                    score = similarity
                
                candidates.append((item, score, similarity))
            except (IndexError, KeyError) as e:
                logger.warning(f"Skipping invalid index {idx}: {e}")
                continue
        
        # Sort by combined score
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        # Apply entropy regularization if enabled (simplified version)
        if entropy_lambda > 0 and len(candidates) > 1:
            # This is a placeholder - full implementation would optimize retrieval
            # to maximize entropy while maintaining relevance
            pass
        
        # Return top k
        items = [c[0] for c in candidates[:k]]
        scores = [c[2] for c in candidates[:k]]  # Return similarity scores
        
        return (items, scores) if return_scores else items
    
    def compress_patterns(self) -> List[MemoryItem]:
        """
        Compress cases into patterns using clustering.
        
        Returns:
            List of created pattern items
        """
        if not getattr(self.cfg, 'enable_compression', True):
            return []
        
        if len(self.case_ids) < MIN_CASES_FOR_COMPRESSION:
            return []
        
        # Use window if specified
        window = getattr(self.cfg, 'compression_window', len(self.case_ids))
        case_ids_to_compress = (
            self.case_ids[-window:] 
            if window < len(self.case_ids) 
            else self.case_ids
        )
        
        if len(case_ids_to_compress) < MIN_CASES_FOR_COMPRESSION:
            return []
        
        # Extract embeddings
        try:
            X = np.stack([
                self.cases[cid].embedding 
                for cid in case_ids_to_compress
            ])
        except (KeyError, ValueError) as e:
            logger.error(f"Failed to extract embeddings: {e}")
            return []
        
        # Determine number of clusters
        n_clusters = min(
            self.cfg.default_k_for_kmeans,
            max(1, len(X) // 10 + 1),
            len(X)
        )
        
        # Use specified clustering method
        cluster_method = getattr(self.cfg, 'compression_cluster_method', CLUSTER_KMEANS)
        
        try:
            if cluster_method == CLUSTER_HDBSCAN:
                try:
                    import hdbscan
                    clusterer = hdbscan.HDBSCAN(min_cluster_size=MIN_CLUSTER_SIZE)
                    labels = clusterer.fit_predict(X)
                except ImportError:
                    logger.warning("HDBSCAN not available, falling back to KMeans")
                    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                    labels = kmeans.fit_predict(X)
            else:
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X)
        except Exception as e:
            logger.error(f"Clustering failed: {e}")
            return []
        
        # Create patterns from clusters
        patterns: Dict[str, MemoryItem] = {}
        
        for label in set(labels):
            if label == -1:  # Noise points in HDBSCAN
                continue
            
            idxs = np.where(labels == label)[0]
            if len(idxs) == 0:
                continue
            
            try:
                # Compute cluster centroid
                emb = np.mean(X[idxs], axis=0).astype(np.float32)
                
                # Create pattern content from first few cases
                pattern_content = " || ".join([
                    self.cases[case_ids_to_compress[i]].content 
                    for i in idxs[:3]
                ])
                
                pid = self._new_id("p")
                pattern = MemoryItem(
                    pid, 
                    pattern_content, 
                    "merged pattern", 
                    emb, 
                    time.time(), 
                    ITEM_TYPE_PATTERN
                )
                patterns[pid] = pattern
            except (KeyError, IndexError) as e:
                logger.warning(f"Failed to create pattern for cluster {label}: {e}")
                continue
        
        self.patterns = patterns
        logger.debug(f"Created {len(patterns)} patterns from {len(case_ids_to_compress)} cases")
        
        return list(patterns.values())

    def save_memory(self, path: str) -> None:
        """
        Save memory state to JSON file.
        
        Args:
            path: Path to save file
        """
        try:
            data = {
                "cases": {cid: c.to_dict() for cid, c in self.cases.items()},
                "patterns": {pid: p.to_dict() for pid, p in self.patterns.items()}
            }
            with open(path, "w", encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            logger.debug(f"Saved memory to {path}")
        except IOError as e:
            logger.error(f"Failed to save memory: {e}")
            raise

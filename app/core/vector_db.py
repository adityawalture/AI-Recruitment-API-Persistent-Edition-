import faiss
import numpy as np
import os
import json
import logging
from typing import List, Dict, Any, Optional
from app.core.embeddings import model

logger = logging.getLogger(__name__)

class VectorStore:
    """
    A simple vector database using FAISS to store and search candidate profiles.
    Supports auto-registration and persistence.
    """
    def __init__(self, storage_dir: str = "storage"):
        self.storage_dir = storage_dir
        self.index_path = os.path.join(storage_dir, "candidate_index.faiss")
        self.metadata_path = os.path.join(storage_dir, "candidate_metadata.json")
        self.dimension = 384  # Dimension for all-MiniLM-L6-v2
        
        if not os.path.exists(storage_dir):
            os.makedirs(storage_dir)
            
        self.index = self._load_index()
        self.metadata = self._load_metadata()

    def _load_index(self):
        """Loads index from disk or creates a new one, attempting GPU usage."""
        index = None
        if os.path.exists(self.index_path):
            try:
                index = faiss.read_index(self.index_path)
                logger.info(f"Loaded FAISS index from {self.index_path}")
            except Exception as e:
                logger.error(f"Error loading FAISS index: {e}")
        
        if index is None:
            # IndexFlatIP + L2 normalization = Cosine Similarity
            index = faiss.IndexFlatIP(self.dimension)
            logger.info("Created new FAISS IndexFlatIP")

        # Attempt to move to GPU if available
        try:
            import torch
            if torch.cuda.is_available():
                res = faiss.StandardGpuResources()
                index = faiss.index_cpu_to_gpu(res, 0, index)
                logger.info("FAISS index successfully moved to GPU")
        except Exception as e:
            # This is common if faiss-gpu is not installed
            logger.info(f"FAISS GPU acceleration not available (using CPU): {e}")
            
        return index

    def _load_metadata(self) -> List[Dict[str, Any]]:
        """Loads profile metadata (texts) from disk."""
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading metadata: {e}")
        return []

    def save(self):
        """Persists the index and metadata to disk."""
        try:
            # Convert GPU index back to CPU before saving if necessary
            save_index = self.index
            # Check if it's a GPU index (using a string check for compatibility)
            if "Gpu" in str(type(self.index)):
                save_index = faiss.index_gpu_to_cpu(self.index)
                
            faiss.write_index(save_index, self.index_path)
            with open(self.metadata_path, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, indent=2)
            logger.debug("VectorStore saved successfully.")
        except Exception as e:
            logger.error(f"Failed to save VectorStore: {e}")

    def add_profile(self, text: str, metadata: Optional[Dict[str, Any]] = None):
        """Adds a new profile to the index if it's not a near-duplicate."""
        if not text or model is None:
            return
        
        # Check for near-duplicates before adding (threshold 0.99)
        max_score, _ = self.search(text, k=1)
        if max_score > 0.98:
            logger.info(f"Profile similarity {max_score:.4f} is too high, skipping auto-registration.")
            return

        # Generate embedding
        embedding = model.encode([text])[0].astype('float32')
        
        # L2 Normalization for Cosine Similarity with IndexFlatIP
        faiss.normalize_L2(embedding.reshape(1, -1))
        
        self.index.add(embedding.reshape(1, -1))
        self.metadata.append({
            "text_snippet": text[:1000],  # Store first 1000 chars for matching context
            "metadata": metadata or {}
        })
        self.save()
        logger.info(f"Added new profile to VectorStore. Total: {self.index.ntotal}")

    def search(self, text: str, k: int = 5):
        """Searches for similar profiles in the index."""
        if not text or model is None or self.index.ntotal == 0:
            return 0.0, []

        embedding = model.encode([text])[0].astype('float32')
        faiss.normalize_L2(embedding.reshape(1, -1))
        
        scores, indices = self.index.search(embedding.reshape(1, -1), k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1 and idx < len(self.metadata):
                results.append({
                    "score": float(score),
                    "content": self.metadata[idx]
                })
        
        max_score = float(scores[0][0]) if len(scores[0]) > 0 else 0.0
        return max_score, results

# Singleton instance
vector_store = VectorStore()

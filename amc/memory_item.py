import time
import numpy as np
class MemoryItem:
    def __init__(self, mid, content,trace, embedding, timestamp=None,mtype="case", provenance=None):
        self.id = mid 
        self.content = content 
        self.trace = trace 
        self.embedding = embedding.astype(np.float32)
        self.timestamp = timestamp or time.time()
        self.type = mtype 
        self.provenance = provenance or {}
        self.usage_count = 0
        self.success_count = 0
        self.last_used = 0
        self.confidence = float(self.provenance.get("confidence", 0.5))
        self.utility = float(self.provenance.get("initial_utility", 0.1))

    def to_dict(self):
        return {
            "id": self.id,
            "content": self.content,
            "trace": self.trace,
            "timestamp": self.timestamp,
            "type": self.type,
            "usage_count": self.usage_count,
            "success_count": self.success_count,
            "last_used": self.last_used,
            "confidence": self.confidence,
            "utility": self.utility,
            "provenance":  self.provenance
        }
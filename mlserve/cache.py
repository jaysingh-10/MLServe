"""
Redis-backed response cache for model predictions.

Caching is essential for production ML serving:
- Avoid redundant computation for duplicate requests
- Reduce load on expensive GPU/model resources
- Improve p50/p95 latency significantly

Uses content-based hashing so identical inputs always produce the same cache key.
"""

import redis
import hashlib
import json
import pickle
import logging
from typing import Optional, Any

logger = logging.getLogger(__name__)


class ResponseCache:
    """
    Cache model predictions with automatic TTL and hit/miss tracking.
    
    Uses SHA-256 hashing of input data for deterministic cache keys.
    Serializes predictions with pickle to support numpy arrays.
    """
    
    def __init__(
        self, 
        redis_url: str = "redis://localhost:6379",
        ttl: int = 3600,
        key_prefix: str = "mlserve:"
    ):
        try:
            self.client = redis.from_url(redis_url, decode_responses=False)
            self.client.ping()
            logger.info(f"Connected to Redis at {redis_url}")
        except redis.ConnectionError as e:
            logger.error(f"Failed to connect to Redis: {e}")
            raise
        
        self.ttl = ttl
        self.key_prefix = key_prefix
        
        self.hits = 0
        self.misses = 0
    
    def _generate_cache_key(self, input_data: Any) -> str:
        """
        Generate deterministic cache key from input.
        
        SHA-256 ensures:
        - Same input always produces same key (determinism)
        - Different inputs produce different keys (collision resistance)
        - Fixed-length keys regardless of input size (efficient storage)
        """
        try:
            if hasattr(input_data, 'tobytes'):
                data_bytes = input_data.tobytes()
            else:
                data_bytes = json.dumps(input_data, sort_keys=True).encode()
        except Exception as e:
            logger.warning(f"Failed to serialize input for caching: {e}")
            # Uncacheable inputs get unique keys to prevent false cache hits
            return f"{self.key_prefix}uncacheable_{id(input_data)}"
        
        hash_obj = hashlib.sha256(data_bytes)
        return f"{self.key_prefix}{hash_obj.hexdigest()}"
    
    def get(self, input_data: Any) -> Optional[Any]:
        cache_key = self._generate_cache_key(input_data)
        
        try:
            cached_bytes = self.client.get(cache_key)
            
            if cached_bytes is not None:
                self.hits += 1
                result = pickle.loads(cached_bytes)
                logger.debug(f"Cache HIT: {cache_key[:20]}...")
                return result
            else:
                self.misses += 1
                logger.debug(f"Cache MISS: {cache_key[:20]}...")
                return None
                
        except Exception as e:
            logger.error(f"Cache get error: {e}")
            self.misses += 1
            return None
    
    def set(self, input_data: Any, prediction: Any) -> bool:
        cache_key = self._generate_cache_key(input_data)
        
        try:
            prediction_bytes = pickle.dumps(prediction)
            self.client.setex(cache_key, self.ttl, prediction_bytes)
            logger.debug(f"Cached: {cache_key[:20]}...")
            return True
            
        except Exception as e:
            logger.error(f"Cache set error: {e}")
            return False
    
    def get_stats(self) -> dict:
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        
        return {
            "hits": self.hits,
            "misses": self.misses,
            "total": total,
            "hit_rate_percent": round(hit_rate, 2)
        }
    
    def clear(self) -> int:
        pattern = f"{self.key_prefix}*"
        keys = self.client.keys(pattern)
        
        if keys:
            deleted = self.client.delete(*keys)
            logger.info(f"Cleared {deleted} cache entries")
            return deleted
        
        return 0
    
    def get_info(self) -> dict:
        """Get Redis memory usage stats."""
        try:
            info = self.client.info('memory')
            return {
                "used_memory_human": info.get('used_memory_human', 'unknown'),
                "used_memory_peak_human": info.get('used_memory_peak_human', 'unknown'),
                "keys": self.client.dbsize()
            }
        except Exception as e:
            logger.error(f"Failed to get Redis info: {e}")
            return {}
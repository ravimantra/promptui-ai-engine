"""
Caching System for Prompt Responses
Reduces costs and improves performance

Mathematical Concepts:
- Cache hit rate = Hits / (Hits + Misses)
- Cost savings = Hit rate × Generation cost
"""

import redis
import hashlib
import json
from typing import Optional, Dict, Any
import os
from dotenv import load_dotenv

load_dotenv()


class PromptCache:
    """
    Redis-based caching for prompt responses
    
    Mathematical Operations:
    - Cache efficiency calculation
    - Cost savings estimation
    """
    
    def __init__(self):
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        try:
            self.redis = redis.from_url(redis_url)
            self.redis.ping()  # Test connection
            self.enabled = True
        except:
            self.redis = None
            self.enabled = False
    
    def _hash_prompt(self, prompt: str, component_type: str) -> str:
        """Generate hash for prompt (cache key)"""
        combined = f"{prompt}:{component_type}"
        return hashlib.sha256(combined.encode()).hexdigest()
    
    def get_cached_response(self, prompt: str, component_type: str) -> Optional[Dict]:
        """
        Get cached response if exists
        
        Returns:
            Cached response or None
        """
        if not self.enabled:
            return None
        
        cache_key = f"prompt:{self._hash_prompt(prompt, component_type)}"
        cached = self.redis.get(cache_key)
        
        if cached:
            return json.loads(cached)
        return None
    
    def cache_response(
        self, 
        prompt: str, 
        component_type: str, 
        response: Dict, 
        ttl: int = 3600
    ):
        """
        Cache response with TTL
        
        Args:
            prompt: User prompt
            component_type: Component type
            response: Response to cache
            ttl: Time to live in seconds (default: 1 hour)
        """
        if not self.enabled:
            return
        
        cache_key = f"prompt:{self._hash_prompt(prompt, component_type)}"
        self.redis.setex(
            cache_key,
            ttl,
            json.dumps(response)
        )
    
    def calculate_cache_efficiency(self, hits: int, misses: int) -> float:
        """
        Mathematical: Cache hit rate
        Hit Rate = Hits / (Hits + Misses)
        """
        total = hits + misses
        if total == 0:
            return 0.0
        return hits / total
    
    def estimate_cost_savings(self, hit_rate: float, generation_cost: float) -> float:
        """
        Mathematical: Cost savings from caching
        Savings = Hit Rate × Generation Cost
        """
        return hit_rate * generation_cost


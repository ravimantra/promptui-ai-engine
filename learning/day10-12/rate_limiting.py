"""
Day 11: Rate Limiting Algorithms

Mathematical Concepts:
- Token Bucket: Tokens added at rate r, max capacity C
- Leaky Bucket: Fixed rate processing
- Sliding Window: Time-based request counting
"""

import time
from typing import Dict, Optional
from collections import deque
import asyncio


class TokenBucketRateLimiter:
    """
    Token Bucket Rate Limiter
    
    Mathematical Model:
    - Bucket capacity: C tokens
    - Refill rate: r tokens/second
    - Request consumes: 1 token
    - Algorithm: Add tokens at rate r, max C tokens
    """
    
    def __init__(self, capacity: int, refill_rate: float):
        """
        Initialize token bucket
        
        Args:
            capacity: Maximum tokens (burst capacity)
            refill_rate: Tokens added per second
        """
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity  # Start with full bucket
        self.last_refill = time.time()
        self._lock = asyncio.Lock()
    
    async def acquire(self, tokens: int = 1) -> bool:
        """
        Try to acquire tokens
        
        Mathematical Process:
        1. Calculate time since last refill: Δt
        2. Add tokens: tokens += refill_rate × Δt
        3. Cap at capacity: tokens = min(tokens, capacity)
        4. If tokens >= requested: allow, else deny
        
        Args:
            tokens: Number of tokens to acquire
        
        Returns:
            True if tokens available, False otherwise
        """
        async with self._lock:
            # Refill tokens based on time elapsed
            now = time.time()
            elapsed = now - self.last_refill
            
            # Add tokens: refill_rate × time_elapsed
            tokens_to_add = self.refill_rate * elapsed
            self.tokens = min(self.capacity, self.tokens + tokens_to_add)
            self.last_refill = now
            
            # Check if enough tokens available
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            else:
                return False
    
    def get_remaining_tokens(self) -> float:
        """Get current token count"""
        return self.tokens


class SlidingWindowRateLimiter:
    """
    Sliding Window Rate Limiter
    
    Mathematical Model:
    - Window size: W seconds
    - Max requests: R per window
    - Track requests in last W seconds
    - Algorithm: Count requests in sliding window
    """
    
    def __init__(self, max_requests: int, window_seconds: int):
        """
        Initialize sliding window limiter
        
        Args:
            max_requests: Maximum requests allowed
            window_seconds: Time window in seconds
        """
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests = deque()  # Store request timestamps
        self._lock = asyncio.Lock()
    
    async def acquire(self) -> bool:
        """
        Try to acquire permission for request
        
        Mathematical Process:
        1. Remove requests outside window: requests < (now - window)
        2. Count requests in window
        3. If count < max_requests: allow, else deny
        
        Returns:
            True if request allowed, False otherwise
        """
        async with self._lock:
            now = time.time()
            window_start = now - self.window_seconds
            
            # Remove old requests outside window
            while self.requests and self.requests[0] < window_start:
                self.requests.popleft()
            
            # Check if under limit
            if len(self.requests) < self.max_requests:
                self.requests.append(now)
                return True
            else:
                return False
    
    def get_remaining_requests(self) -> int:
        """Get remaining requests in current window"""
        return max(0, self.max_requests - len(self.requests))


class RateLimiterManager:
    """
    Manage rate limiters per user/API key
    
    Mathematical: Per-user rate limiting
    - Track rate limiters per identifier
    - Cleanup unused limiters (memory management)
    """
    
    def __init__(self, capacity: int = 100, refill_rate: float = 10.0):
        """
        Initialize manager
        
        Args:
            capacity: Token bucket capacity
            refill_rate: Tokens per second
        """
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.limiters: Dict[str, TokenBucketRateLimiter] = {}
        self._lock = asyncio.Lock()
    
    async def get_limiter(self, identifier: str) -> TokenBucketRateLimiter:
        """
        Get or create rate limiter for identifier
        
        Args:
            identifier: User ID or API key
        
        Returns:
            Rate limiter instance
        """
        async with self._lock:
            if identifier not in self.limiters:
                self.limiters[identifier] = TokenBucketRateLimiter(
                    self.capacity,
                    self.refill_rate
                )
            return self.limiters[identifier]
    
    async def check_rate_limit(self, identifier: str) -> tuple[bool, Optional[float]]:
        """
        Check if request is allowed
        
        Args:
            identifier: User ID or API key
        
        Returns:
            Tuple of (allowed, remaining_tokens)
        """
        limiter = await self.get_limiter(identifier)
        allowed = await limiter.acquire()
        remaining = limiter.get_remaining_tokens() if allowed else None
        
        return allowed, remaining


# Example usage
async def demonstrate_rate_limiting():
    """
    Demonstrate rate limiting algorithms
    """
    print("=== Rate Limiting Algorithms ===\n")
    
    # Token Bucket
    print("1. Token Bucket Rate Limiter:")
    print("   Capacity: 10 tokens")
    print("   Refill rate: 2 tokens/second\n")
    
    limiter = TokenBucketRateLimiter(capacity=10, refill_rate=2.0)
    
    # Simulate burst of requests
    print("   Simulating 15 requests:")
    for i in range(15):
        allowed = await limiter.acquire()
        remaining = limiter.get_remaining_tokens()
        status = "✓ Allowed" if allowed else "✗ Denied"
        print(f"   Request {i+1}: {status} (remaining: {remaining:.1f})")
        
        if i == 9:
            print("\n   Waiting 2 seconds for refill...")
            await asyncio.sleep(2)
    
    # Sliding Window
    print("\n\n2. Sliding Window Rate Limiter:")
    print("   Max requests: 5 per 10 seconds\n")
    
    window_limiter = SlidingWindowRateLimiter(max_requests=5, window_seconds=10)
    
    print("   Simulating 8 requests:")
    for i in range(8):
        allowed = await window_limiter.acquire()
        remaining = window_limiter.get_remaining_requests()
        status = "✓ Allowed" if allowed else "✗ Denied"
        print(f"   Request {i+1}: {status} (remaining: {remaining})")
        
        if i == 4:
            print("\n   Waiting 11 seconds for window reset...")
            await asyncio.sleep(11)
    
    # Per-user rate limiting
    print("\n\n3. Per-User Rate Limiting:")
    manager = RateLimiterManager(capacity=5, refill_rate=1.0)
    
    user1 = "user_123"
    user2 = "user_456"
    
    print(f"   User {user1}:")
    for i in range(7):
        allowed, remaining = await manager.check_rate_limit(user1)
        status = "✓" if allowed else "✗"
        print(f"     Request {i+1}: {status} (remaining: {remaining:.1f if remaining else 0})")
    
    print(f"\n   User {user2}:")
    for i in range(3):
        allowed, remaining = await manager.check_rate_limit(user2)
        status = "✓" if allowed else "✗"
        print(f"     Request {i+1}: {status} (remaining: {remaining:.1f if remaining else 0})")


if __name__ == "__main__":
    print("Rate Limiting Algorithms for Production APIs\n")
    print("=" * 50)
    
    asyncio.run(demonstrate_rate_limiting())
    
    print("\n=== Key Takeaways ===")
    print("1. Token Bucket: Good for burst traffic")
    print("2. Sliding Window: Good for steady rate limiting")
    print("3. Per-user limiting: Essential for multi-tenant APIs")
    print("4. Rate limiting protects from abuse and ensures fairness")



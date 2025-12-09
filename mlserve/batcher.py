"""
Dynamic request batcher for ML inference.

Batching is critical for ML serving performance - processing N requests together
is much faster than N individual inferences due to:
1. Amortized model loading overhead
2. Better hardware utilization (vectorization, cache)
3. Reduced context switching

This batcher balances latency (waiting time) vs throughput (batch size).
"""

import asyncio
import time
from typing import List, Any, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class BatchRequest:
    input_data: Any
    future: asyncio.Future
    timestamp: float
    request_id: str


class DynamicBatcher:
    """
    Collects requests over a time window and batches them for inference.
    
    Trade-off: Wait up to `batch_window_ms` to collect more requests (better throughput)
    vs process immediately (better latency). The `max_batch_size` provides an upper
    bound to prevent memory issues and ensure bounded latency.
    """
    
    def __init__(
        self, 
        batch_window_ms: int = 50, 
        max_batch_size: int = 32,
        min_batch_size: int = 1
    ):
        self.batch_window_ms = batch_window_ms
        self.max_batch_size = max_batch_size
        self.min_batch_size = min_batch_size
        
        self.pending_requests: List[BatchRequest] = []
        self.lock = asyncio.Lock()
        self.batch_ready = asyncio.Event()
        
        # Stats
        self.total_requests = 0
        self.total_batches = 0
        self.total_batch_wait_time = 0.0
        
        logger.info(
            f"Batcher initialized: window={batch_window_ms}ms, "
            f"max_batch={max_batch_size}"
        )
    
    async def add_request(self, input_data: Any, request_id: str = None) -> Any:
        """
        Submit a request for batched inference.
        
        Blocks until the request is processed as part of a batch. The request
        may be processed immediately (if max batch size is reached) or after
        waiting up to batch_window_ms for more requests to arrive.
        """
        future = asyncio.Future()
        request = BatchRequest(
            input_data=input_data,
            future=future,
            timestamp=time.time(),
            request_id=request_id or f"req_{self.total_requests}"
        )
        
        async with self.lock:
            self.pending_requests.append(request)
            self.total_requests += 1
            self.batch_ready.set()
            
            logger.debug(
                f"Request {request.request_id} queued "
                f"(pending: {len(self.pending_requests)})"
            )
        
        return await future
    
    async def get_batch(self) -> List[BatchRequest]:
        """
        Wait for and return the next batch of requests.
        
        Returns a batch when either:
        1. max_batch_size requests have accumulated (process immediately)
        2. batch_window_ms has elapsed since first request (process partial batch)
        
        This is called by the background batch processor task.
        """
        while True:
            await self.batch_ready.wait()
            
            deadline = time.time() + (self.batch_window_ms / 1000.0)
            batch_start_time = time.time()
            
            while True:
                async with self.lock:
                    current_size = len(self.pending_requests)
                    
                    # Hit max size - process immediately for bounded latency
                    if current_size >= self.max_batch_size:
                        batch = self.pending_requests[:self.max_batch_size]
                        self.pending_requests = self.pending_requests[self.max_batch_size:]
                        
                        if not self.pending_requests:
                            self.batch_ready.clear()
                        
                        self._update_stats(batch, batch_start_time)
                        logger.debug(f"Batch ready (max size): {len(batch)}")
                        return batch
                    
                    # Deadline reached - process what we have
                    if current_size >= self.min_batch_size and time.time() >= deadline:
                        batch = self.pending_requests[:]
                        self.pending_requests = []
                        self.batch_ready.clear()
                        
                        self._update_stats(batch, batch_start_time)
                        logger.debug(f"Batch ready (timeout): {len(batch)}")
                        return batch
                
                # Brief sleep to avoid busy-waiting (balance CPU vs responsiveness)
                await asyncio.sleep(0.001)
                
                # Double-check deadline after sleep
                if time.time() >= deadline:
                    async with self.lock:
                        if len(self.pending_requests) > 0:
                            batch = self.pending_requests[:]
                            self.pending_requests = []
                            self.batch_ready.clear()
                            
                            self._update_stats(batch, batch_start_time)
                            logger.debug(f"Batch ready (final timeout): {len(batch)}")
                            return batch
    
    def _update_stats(self, batch: List[BatchRequest], start_time: float):
        self.total_batches += 1
        self.total_batch_wait_time += time.time() - start_time
    
    def get_stats(self) -> dict:
        avg_wait = (
            self.total_batch_wait_time / self.total_batches 
            if self.total_batches > 0 else 0
        )
        avg_batch = (
            self.total_requests / self.total_batches 
            if self.total_batches > 0 else 0
        )
        
        return {
            "total_requests": self.total_requests,
            "total_batches": self.total_batches,
            "avg_batch_size": round(avg_batch, 2),
            "avg_batch_wait_ms": round(avg_wait * 1000, 2),
            "pending_requests": len(self.pending_requests)
        }
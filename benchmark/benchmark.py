"""
Load testing script for MLServe.

Tests throughput, latency percentiles, and cache effectiveness under
concurrent load to demonstrate the performance benefits of batching and caching.
"""

import asyncio
import aiohttp
import time
import numpy as np
from typing import List, Tuple
import sys


async def send_request(
    session: aiohttp.ClientSession, 
    url: str, 
    data: List[float],
    request_id: int
) -> Tuple[float, bool, int]:
    """Send a single request and return (latency, from_cache, request_id)."""
    start = time.time()
    try:
        async with session.post(url, json={"input_data": data}) as resp:
            if resp.status == 200:
                result = await resp.json()
                latency = time.time() - start
                return latency, result.get('from_cache', False), request_id
            else:
                return time.time() - start, False, request_id
    except Exception as e:
        print(f"Request {request_id} failed: {e}")
        return time.time() - start, False, request_id


async def benchmark(
    url: str = "http://localhost:8000/predict",
    num_requests: int = 100,
    unique_inputs: int = 50,
    concurrent: int = 10
):
    """
    Run benchmark with configurable parameters.
    
    Args:
        url: Prediction endpoint
        num_requests: Total requests to send
        unique_inputs: Number of unique inputs (rest are duplicates for cache testing)
        concurrent: Number of concurrent requests
    """
    print(f"\n{'='*60}")
    print(f"MLServe Benchmark")
    print(f"{'='*60}")
    print(f"Total requests:    {num_requests}")
    print(f"Unique inputs:     {unique_inputs}")
    print(f"Concurrent:        {concurrent}")
    print(f"{'='*60}\n")
    
    # Generate inputs: unique_inputs unique ones, rest are duplicates
    print("Generating test data...")
    unique_data = [
        np.random.randn(3, 224, 224).astype(np.float32).flatten().tolist()
        for _ in range(unique_inputs)
    ]
    
    # Create full dataset with duplicates for cache testing
    inputs = []
    for i in range(num_requests):
        inputs.append(unique_data[i % unique_inputs])
    
    # Shuffle to avoid sequential cache hits
    np.random.shuffle(inputs)
    
    print(f"Sending {num_requests} requests...\n")
    
    # Send requests with concurrency control
    start_time = time.time()
    
    async with aiohttp.ClientSession() as session:
        # Use semaphore to control concurrency
        semaphore = asyncio.Semaphore(concurrent)
        
        async def bounded_request(data, req_id):
            async with semaphore:
                return await send_request(session, url, data, req_id)
        
        tasks = [bounded_request(data, i) for i, data in enumerate(inputs)]
        results = await asyncio.gather(*tasks)
    
    total_time = time.time() - start_time
    
    # Analyze results
    latencies = [r[0] for r in results]
    cache_hits = sum(1 for r in results if r[1])
    cache_misses = len(results) - cache_hits
    
    latencies_ms = [l * 1000 for l in latencies]
    latencies_ms.sort()
    
    # Calculate percentiles
    p50 = latencies_ms[int(len(latencies_ms) * 0.50)]
    p90 = latencies_ms[int(len(latencies_ms) * 0.90)]
    p95 = latencies_ms[int(len(latencies_ms) * 0.95)]
    p99 = latencies_ms[int(len(latencies_ms) * 0.99)]
    
    throughput = num_requests / total_time
    
    # Print results
    print(f"\n{'='*60}")
    print(f"Results")
    print(f"{'='*60}")
    print(f"\nThroughput:")
    print(f"  {throughput:.1f} requests/second")
    print(f"  Total time: {total_time:.2f}s")
    
    print(f"\nLatency (milliseconds):")
    print(f"  p50 (median): {p50:.1f}ms")
    print(f"  p90:          {p90:.1f}ms")
    print(f"  p95:          {p95:.1f}ms")
    print(f"  p99:          {p99:.1f}ms")
    print(f"  min:          {min(latencies_ms):.1f}ms")
    print(f"  max:          {max(latencies_ms):.1f}ms")
    print(f"  mean:         {np.mean(latencies_ms):.1f}ms")
    
    print(f"\nCache Performance:")
    print(f"  Cache hits:   {cache_hits} ({cache_hits/len(results)*100:.1f}%)")
    print(f"  Cache misses: {cache_misses} ({cache_misses/len(results)*100:.1f}%)")
    
    # Separate cache hit vs miss latencies
    cache_hit_latencies = [r[0] * 1000 for r in results if r[1]]
    cache_miss_latencies = [r[0] * 1000 for r in results if not r[1]]
    
    if cache_hit_latencies:
        print(f"\nCache Hit Latency:")
        print(f"  mean: {np.mean(cache_hit_latencies):.1f}ms")
        print(f"  p50:  {np.percentile(cache_hit_latencies, 50):.1f}ms")
    
    if cache_miss_latencies:
        print(f"\nCache Miss Latency:")
        print(f"  mean: {np.mean(cache_miss_latencies):.1f}ms")
        print(f"  p50:  {np.percentile(cache_miss_latencies, 50):.1f}ms")
    
    if cache_hit_latencies and cache_miss_latencies:
        speedup = np.mean(cache_miss_latencies) / np.mean(cache_hit_latencies)
        print(f"\nCache Speedup: {speedup:.1f}x faster")
    
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    # Default benchmark
    if len(sys.argv) == 1:
        asyncio.run(benchmark(
            num_requests=200,
            unique_inputs=100,
            concurrent=20
        ))
    # Custom benchmark
    elif len(sys.argv) == 4:
        asyncio.run(benchmark(
            num_requests=int(sys.argv[1]),
            unique_inputs=int(sys.argv[2]),
            concurrent=int(sys.argv[3])
        ))
    else:
        print("Usage: python benchmark.py [num_requests] [unique_inputs] [concurrent]")
        print("Example: python benchmark.py 500 250 50")
        sys.exit(1)
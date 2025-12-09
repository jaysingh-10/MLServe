"""
Prometheus metrics for observability.

Key metrics for ML serving:
- Latency percentiles (p50, p90, p99) - SLO tracking
- Throughput - requests/second
- Cache hit rate - cost efficiency
- Batch size distribution - batching effectiveness
"""

from prometheus_client import (
    Counter, 
    Histogram, 
    Gauge,
    generate_latest,
    REGISTRY
)
import logging

logger = logging.getLogger(__name__)

request_total = Counter(
    'mlserve_requests_total',
    'Total inference requests',
    ['status']
)

request_latency = Histogram(
    'mlserve_request_latency_seconds',
    'End-to-end request latency',
    buckets=[0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0]
)

cache_hits = Counter('mlserve_cache_hits_total', 'Cache hits')
cache_misses = Counter('mlserve_cache_misses_total', 'Cache misses')
cache_hit_rate = Gauge('mlserve_cache_hit_rate', 'Cache hit rate percentage')

batch_size = Histogram(
    'mlserve_batch_size',
    'Batch size distribution',
    buckets=[1, 2, 4, 8, 16, 24, 32, 48, 64]
)

batch_wait_time = Histogram(
    'mlserve_batch_wait_seconds',
    'Time waiting for batch to fill',
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2]
)

inference_latency = Histogram(
    'mlserve_inference_latency_seconds',
    'Model inference time only',
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0]
)

active_requests = Gauge(
    'mlserve_active_requests',
    'Requests currently in flight'
)

pending_batch_requests = Gauge(
    'mlserve_pending_batch_requests',
    'Requests waiting in batch queue'
)


def get_metrics() -> bytes:
    return generate_latest(REGISTRY)


def update_cache_hit_rate(hits: int, total: int):
    if total > 0:
        hit_rate = (hits / total) * 100
        cache_hit_rate.set(hit_rate)


logger.info("Prometheus metrics initialized")
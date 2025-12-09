"""
MLServe - High-performance model serving with batching and caching.

FastAPI server that orchestrates the batcher, cache, and model to provide
efficient inference with automatic batching and response caching.
"""

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field
from typing import List, Optional
import asyncio
import time
import numpy as np
import logging
from contextlib import asynccontextmanager

from .batcher import DynamicBatcher
from .cache import ResponseCache
from .model import ONNXModel
from . import metrics

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global components (initialized at startup)
batcher: Optional[DynamicBatcher] = None
cache: Optional[ResponseCache] = None
model: Optional[ONNXModel] = None
batch_processor_task: Optional[asyncio.Task] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager for startup and shutdown."""
    logger.info("Starting MLServe...")
    
    global batcher, cache, model, batch_processor_task
    
    batcher = DynamicBatcher(
        batch_window_ms=50,
        max_batch_size=32,
        min_batch_size=1
    )
    
    cache = ResponseCache(
        redis_url="redis://localhost:6379",
        ttl=3600
    )
    
    model = ONNXModel("resnet50.onnx")
    
    batch_processor_task = asyncio.create_task(batch_processor())
    logger.info("Batch processor started")
    
    logger.info("MLServe started successfully")
    
    yield
    
    logger.info("Shutting down MLServe...")
    if batch_processor_task:
        batch_processor_task.cancel()
        try:
            await batch_processor_task
        except asyncio.CancelledError:
            pass
    logger.info("MLServe shutdown complete")


app = FastAPI(
    title="MLServe",
    description="High-performance model serving with automatic batching and caching",
    version="1.0.0",
    lifespan=lifespan
)


class PredictRequest(BaseModel):
    """Inference request for ResNet50: flattened [3, 224, 224] = 150528 values"""
    input_data: List[float] = Field(..., description="Flattened input tensor", min_items=1)


class PredictResponse(BaseModel):
    """Inference response model."""
    predictions: List[float] = Field(..., description="Model predictions")
    latency_ms: float = Field(..., description="Total request latency in milliseconds")
    from_cache: bool = Field(..., description="Whether result came from cache")


class StatsResponse(BaseModel):
    """System statistics response."""
    batcher: dict
    cache: dict
    redis: dict


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """
    Run model inference on input data.
    
    Requests are automatically batched with concurrent requests for improved
    throughput. Results are cached to avoid redundant computation.
    """
    start_time = time.time()
    request_id = f"req_{int(time.time() * 1000)}"
    
    metrics.active_requests.inc()
    
    try:
        # Convert and validate input
        input_array = np.array(request.input_data, dtype=np.float32)
        
        expected_size = 3 * 224 * 224
        if input_array.size != expected_size:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid input size. Expected {expected_size}, got {input_array.size}"
            )
        
        input_array = input_array.reshape(3, 224, 224)
        
        # Check cache first
        cached_result = cache.get(input_array)
        
        if cached_result is not None:
            metrics.cache_hits.inc()
            metrics.request_total.labels(status='success').inc()
            
            latency = (time.time() - start_time) * 1000
            metrics.request_latency.observe(time.time() - start_time)
            
            logger.info(f"{request_id}: Cache HIT (latency={latency:.1f}ms)")
            
            return PredictResponse(
                predictions=cached_result.tolist(),
                latency_ms=round(latency, 2),
                from_cache=True
            )
        
        # Cache miss - add to batch queue
        metrics.cache_misses.inc()
        
        logger.debug(f"{request_id}: Cache MISS, adding to batch queue")
        
        # This blocks until batch is processed
        prediction = await batcher.add_request(input_array, request_id)
        
        # Cache the result
        cache.set(input_array, prediction)
        
        # Update metrics
        metrics.request_total.labels(status='success').inc()
        latency = (time.time() - start_time) * 1000
        metrics.request_latency.observe(time.time() - start_time)
        
        cache_stats = cache.get_stats()
        metrics.update_cache_hit_rate(cache_stats['hits'], cache_stats['total'])
        
        logger.info(f"{request_id}: Prediction complete (latency={latency:.1f}ms)")
        
        return PredictResponse(
            predictions=prediction.tolist(),
            latency_ms=round(latency, 2),
            from_cache=False
        )
        
    except HTTPException:
        raise
    except Exception as e:
        metrics.request_total.labels(status='error').inc()
        logger.error(f"{request_id}: Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        metrics.active_requests.dec()


async def batch_processor():
    """
    Background task that processes batches of requests.
    
    Continuously waits for batches, runs inference, and returns results.
    """
    logger.info("Batch processor started")
    
    while True:
        try:
            batch_requests = await batcher.get_batch()
            batch_size = len(batch_requests)
            
            logger.debug(f"Processing batch of size {batch_size}")
            
            inputs = [req.input_data for req in batch_requests]
            
            metrics.batch_size.observe(batch_size)
            metrics.pending_batch_requests.set(len(batcher.pending_requests))
            
            # Run batched inference
            inference_start = time.time()
            try:
                predictions = model.predict_batch(inputs)
                inference_time = time.time() - inference_start
                metrics.inference_latency.observe(inference_time)
                
                logger.debug(
                    f"Batch inference complete: size={batch_size}, "
                    f"time={inference_time*1000:.1f}ms"
                )
                
            except Exception as e:
                logger.error(f"Batch inference failed: {e}")
                for req in batch_requests:
                    if not req.future.done():
                        req.future.set_exception(e)
                continue
            
            # Return results to individual requests
            for req, pred in zip(batch_requests, predictions):
                if not req.future.done():
                    req.future.set_result(pred)
            
        except asyncio.CancelledError:
            logger.info("Batch processor cancelled")
            break
        except Exception as e:
            logger.error(f"Batch processor error: {e}")
            await asyncio.sleep(0.1)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "cache_connected": cache is not None,
        "batcher_active": batcher is not None
    }


@app.get("/stats", response_model=StatsResponse)
async def stats():
    """Get system statistics."""
    return StatsResponse(
        batcher=batcher.get_stats() if batcher else {},
        cache=cache.get_stats() if cache else {},
        redis=cache.get_info() if cache else {}
    )


@app.get("/metrics")
async def get_metrics():
    """Prometheus metrics endpoint."""
    return Response(
        content=metrics.get_metrics(),
        media_type="text/plain"
    )


@app.post("/cache/clear")
async def clear_cache():
    """Clear the response cache."""
    if cache:
        deleted = cache.clear()
        return {"message": f"Cleared {deleted} cache entries"}
    return {"message": "Cache not available"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "mlserve.server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
# MLServe - Production ML Inference Framework

High-performance model serving framework demonstrating production ML infrastructure patterns: dynamic request batching, intelligent caching, GPU acceleration, and comprehensive observability.

**[📊 GPU Performance Analysis (Colab)](notebooks/gpu_benchmark.ipynb)**

---

## Highlights

- **14x GPU Speedup**: CUDA-accelerated inference achieving 1,724 inferences/second with 0.58ms per-input latency
- **Dynamic Request Batching**: Configurable batching windows with automatic fixed/dynamic batch detection
- **Intelligent Caching**: Redis-backed response cache with content-based hashing and 1.4x speedup
- **Production Observability**: Prometheus metrics for latency (p50/p90/p99), cache rates, batch sizes
- **Multi-Model Support**: Handles both fixed and dynamic batch ONNX models transparently
- **90% Cost Reduction**: GPU deployment reduces inference cost from $0.87 to $0.08 per million inferences

---

## Quick Start

### Local Development (CPU)
```bash
# Install dependencies
pip install -r requirements.txt

# Start Redis
docker-compose up -d

# Export model with dynamic batching
python scripts/export_dynamic_model.py

# Start server
python -m mlserve.server

# Run benchmark
python benchmark/benchmark.py
```

### GPU Analysis (Google Colab)

Open [`notebooks/gpu_benchmark.ipynb`](notebooks/gpu_benchmark.ipynb) in Google Colab with GPU runtime (T4) to see:
- CPU vs GPU performance comparison across batch sizes 1-64
- Optimal batch size detection for latency constraints
- Cost analysis ($/million inferences)
- Throughput vs latency trade-off visualization

---

## Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Server                         │
│                    (Async Endpoints)                        │
└────────────────────┬────────────────────────────────────────┘
                     │
           ┌─────────┴──────────┐
           │                    │
           ▼                    ▼
    ┌─────────────┐      ┌─────────────┐
    │   Redis     │      │   Request   │
    │   Cache     │◄─────┤   Batcher   │
    └─────────────┘      └──────┬──────┘
                                │
                         ┌──────┴───────┐
                         │              │
                         ▼              ▼
                  ┌────────────┐  ┌────────────┐
                  │ ONNX Model │  │ Prometheus │
                  │  (CPU/GPU) │  │  Metrics   │
                  └────────────┘  └────────────┘
```

### Key Components

**Dynamic Batcher** (`mlserve/batcher.py`)
- Collects requests over configurable time window (default: 50ms)
- Trades off latency (waiting) vs throughput (batch efficiency)
- Processes up to 32 requests per batch

**Response Cache** (`mlserve/cache.py`)
- SHA-256 content hashing for deterministic cache keys
- Redis backend with TTL-based expiration
- Bypasses batching queue for immediate response

**Model Loader** (`mlserve/model.py`)
- Automatic detection of dynamic vs fixed batch models
- GPU provider detection (CUDA/CPU) with graceful fallback
- ONNX Runtime optimization (graph-level, thread configuration)

**Prometheus Metrics** (`mlserve/metrics.py`)
- Request latency histograms (p50/p90/p99)
- Cache hit rate tracking
- Batch size distribution
- Active request gauges

---

## Performance Results

### GPU Acceleration (Google Colab - NVIDIA T4)

**SqueezeNet Dynamic Batching Performance:**

| Batch Size | CPU Latency/Input | GPU Latency/Input | Speedup | GPU Throughput |
|------------|-------------------|-------------------|---------|----------------|
| 1 | 9.5ms | 1.5ms | 6.3x | 667 inf/s |
| 2 | 9.0ms | 0.7ms | 12.9x | 1,429 inf/s |
| 4 | 11.0ms | 0.6ms | 18.3x | 1,667 inf/s |
| 8 | 10.3ms | 0.6ms | 17.2x | 1,667 inf/s |
| 16 | 10.8ms | 0.6ms | 18.0x | 1,667 inf/s |
| 32 | 11.0ms | 0.6ms | 18.3x | 1,667 inf/s |
| 64 | 11.1ms | 0.6ms | 18.5x | 1,724 inf/s |

**Average GPU speedup: 13.9x**

**Key Metrics:**
- **Peak throughput**: 1,724 inferences/second on T4 GPU
- **Optimal batch size**: 8-64 for best throughput
- **Per-input latency**: 0.58ms at optimal batch sizes
- **Cost savings**: 90% reduction vs CPU ($0.08 vs $0.87 per million inferences)

*See [gpu_benchmark.ipynb](notebooks/gpu_benchmark.ipynb) for complete analysis with visualizations*

---

### Local CPU Inference (Production API)

**End-to-End API Performance** (includes network, serialization, orchestration):

| Metric | Value | Notes |
|--------|-------|-------|
| **Throughput** | 17 req/s | 60 concurrent clients |
| **p50 Latency** | 2.8s | Includes 150KB JSON serialization |
| **p90 Latency** | 4.4s | Full API round-trip |
| **p99 Latency** | 6.9s | Tail latency under load |
| **Cache Hit Rate** | 48% | ~50% duplicate requests |
| **Cache Speedup** | 1.4x | 2.4s (hit) vs 3.5s (miss) |

**Pure Inference Performance** (no API overhead):
- SqueezeNet dynamic batch: 46ms for 8 inputs (5.8ms per input)
- ResNet50 fixed batch: 212ms for 8 inputs (26.5ms per input, sequential fallback)

**Architecture Validation:**
- ✅ Dynamic batching correctly detected and utilized
- ✅ Cache bypasses batching queue for faster response
- ✅ System handles 500 requests with 60 concurrent clients stably
- ✅ Automatic fallback for fixed batch size models

**Production Insight**: API latency is dominated by network serialization of large tensors (150KB JSON payloads). Pure GPU inference (0.6ms) is ~4,600x faster than full API round-trip (2.8s). For latency-critical applications, consider:
- Binary protocols (gRPC with protobuf)
- Image compression (JPEG) with server-side decoding
- Edge deployment to reduce network hops

---

## API Endpoints

### Inference
```bash
POST /predict
```

**Request:**
```json
{
  "input_data": [150528 float values]
}
```
*Flattened 3×224×224 tensor*

**Response:**
```json
{
  "predictions": [1000 float values],
  "latency_ms": 45.2,
  "from_cache": false
}
```

### Monitoring

- `GET /health` - Health check with component status and model info
- `GET /stats` - System statistics (batcher, cache, Redis, model)
- `GET /metrics` - Prometheus metrics endpoint
- `POST /cache/clear` - Clear response cache

**Example:**
```bash
# Check system health
curl http://localhost:8000/health | python3 -m json.tool

# Get detailed statistics
curl http://localhost:8000/stats | python3 -m json.tool

# Prometheus metrics
curl http://localhost:8000/metrics
```

---

## Key Design Decisions

### 1. Dynamic Batching
**Trade-off**: Wait up to 50ms to collect requests (higher throughput) vs process immediately (lower latency)

**Why**: Processing 64 requests in one inference call is 14x faster per input than 64 individual calls due to better GPU utilization and vectorization.

**Implementation**: AsyncIO-based batcher collects requests in a queue, processes batches at configured intervals or when max batch size is reached.

### 2. Cache-First Architecture
**Decision**: Check cache before adding to batch queue

**Impact**: Cache hits return in <10ms (pure Redis lookup) without batching delay. Dramatically improves p50/p90 latency for duplicate requests.

**Implementation**: Content-based SHA-256 hashing ensures deterministic cache keys. TTL prevents stale predictions.

### 3. Automatic Batch Detection
**Challenge**: ONNX Model Zoo models typically have fixed batch_size=1

**Solution**: Runtime detection with automatic fallback to sequential processing ensures compatibility with all models while optimizing for dynamic batch models.

**Implementation**: Test model with batch_size=2 during initialization. If successful, use true batching. If dimension error, use sequential processing.

### 4. GPU Provider Detection
**Implementation**: Automatic CUDA detection with CPU fallback

**Benefit**: Same codebase works across development (CPU) and production (GPU) environments without configuration changes.

**Code**:
```python
providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
# ONNX Runtime automatically uses first available provider
```

---

## Production Considerations

### Observability
- Prometheus metrics expose p50/p90/p99 latency for SLO tracking
- Cache hit rate monitoring identifies optimization opportunities
- Batch size distribution validates batching effectiveness
- Active request gauges enable autoscaling decisions

### Scalability
- Horizontal scaling via load balancer (stateless application tier)
- Redis cluster for distributed cache with high availability
- Multiple ONNX Runtime sessions for higher concurrency
- GPU instance pooling for cost optimization

### Cost Optimization
**GPU Deployment Economics** (based on Colab benchmark):
- AWS g4dn.xlarge (T4 GPU): $0.526/hour
- Throughput: 1,724 inferences/second
- Cost per million inferences: **$0.08**

**CPU Baseline**:
- AWS c5.2xlarge: $0.34/hour
- Throughput: ~124 inferences/second (estimated from benchmark)
- Cost per million inferences: **$0.87**

**Savings: 90%** when using GPU for high-throughput serving

---

## Project Structure
```
mlserve/
├── mlserve/
│   ├── __init__.py
│   ├── server.py          # FastAPI application with async handlers
│   ├── batcher.py         # Dynamic request batching engine
│   ├── cache.py           # Redis cache layer with content hashing
│   ├── model.py           # ONNX Runtime wrapper with GPU support
│   └── metrics.py         # Prometheus metrics collection
├── benchmark/
│   └── benchmark.py       # Async load testing framework
├── notebooks/
│   └── gpu_benchmark.ipynb # GPU performance analysis (Colab)
├── scripts/
│   └── export_dynamic_model.py  # PyTorch to ONNX export utility
├── docker-compose.yml     # Redis service configuration
├── requirements.txt       # Python dependencies
└── README.md
```

---

## Technical Stack

- **Web Framework**: FastAPI (async/await for high concurrency)
- **ML Runtime**: ONNX Runtime (CPU/GPU providers)
- **Cache**: Redis (distributed caching)
- **Metrics**: Prometheus (observability)
- **Load Testing**: aiohttp (async HTTP client)
- **Model Export**: PyTorch → ONNX with dynamic_axes

---

## Development

### Export Custom Models
```bash
# Export SqueezeNet with dynamic batching (default)
python scripts/export_dynamic_model.py

# Export ResNet18
python scripts/export_dynamic_model.py resnet18
```

Models are exported with `dynamic_axes` for batch dimension:
```python
torch.onnx.export(
    model, dummy_input, output_path,
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
)
```

### Run Tests
```bash
# Test dynamic batching
python3 -c "
from mlserve.model import ONNXModel, create_dummy_input
model = ONNXModel('squeezenet_dynamic.onnx')
print(f'Dynamic batch: {model.supports_dynamic_batch}')
"

# Load test with varying concurrency
python benchmark/benchmark.py 200 100 20  # 200 requests, 100 unique, 20 concurrent
python benchmark/benchmark.py 500 250 60  # Higher load
```

### GPU Support

For GPU inference, install ONNX Runtime GPU build:
```bash
pip install onnxruntime-gpu
```

The framework automatically detects and uses CUDA if available:
```python
# Automatic provider selection in mlserve/model.py
available = ort.get_available_providers()
if 'CUDAExecutionProvider' in available:
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
```

---

## Key Learnings

### ML Infrastructure Patterns
- **Request batching is critical for GPU utilization**: 14x throughput improvement through batching
- **Intelligent caching eliminates redundant computation**: 1.4x improvement for duplicate requests
- **Provider abstraction enables portability**: Same code works on CPU/GPU with automatic detection
- **Observability is non-negotiable**: Metrics expose system behavior for debugging and optimization

### Production Trade-offs
- **Latency vs Throughput**: Configurable batch window (50ms) balances real-time requirements with efficiency
- **Cache vs Fresh Inference**: Content hashing ensures deterministic cache behavior
- **Fixed vs Dynamic Batching**: Runtime detection enables broad model compatibility while optimizing for modern architectures
- **Network overhead dominates end-to-end latency**: 150KB JSON payloads take 2.7s while inference takes 5ms

### System Design
- **Async processing enables high concurrency**: Non-blocking batch collection scales to hundreds of concurrent requests
- **Graceful degradation ensures reliability**: Automatic fallback to sequential processing when dynamic batching unavailable
- **Cost-aware architecture**: GPU acceleration provides 90% cost reduction at scale

### ONNX Export Challenges
- **Model Zoo models have fixed batch sizes**: Pre-exported models typically lack dynamic_axes
- **Custom export required for dynamic batching**: Must export models yourself with proper configuration
- **Reshape operations can break dynamic batching**: Some architectures have fixed-size reshape nodes incompatible with dynamic batching

---

## Future Enhancements

- **Model versioning**: A/B testing and canary deployments
- **Request prioritization**: SLO-based queue management
- **Adaptive batching**: Dynamic batch size based on load
- **Multi-model serving**: Single server hosting multiple models
- **Binary protocols**: gRPC for lower serialization overhead
- **Distributed tracing**: OpenTelemetry integration
- **Auto-scaling**: Kubernetes HPA based on custom metrics

---

## License

MIT - This is a learning project demonstrating ML infrastructure concepts.

---

**Built to demonstrate production ML serving patterns for ML infrastructure engineering roles.**

*Showcases: System design, performance optimization, observability, cost analysis, and production-grade code quality.*
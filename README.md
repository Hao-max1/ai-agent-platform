# AI Agent Platform

Enterprise-grade AI Agent platform for intelligent customer service, featuring:
- **LLM Gateway**: Unified model access with routing, rate limiting, and circuit breaking
- **Agent Engine**: Plan-Execute-Reflect loop with tool orchestration
- **Knowledge Management**: RAG pipeline with hybrid retrieval and reranking
- **Memory Management**: Multi-tier memory (working, short-term, long-term)
- **Security & Compliance**: Multi-layer security, audit logging, RBAC
- **Multi-tenant**: Data isolation, quota management, per-tenant configuration
- **Observability**: Metrics, tracing, logging, and evaluation framework

## Quick Start

### Prerequisites
- Python 3.11+
- Docker & Docker Compose
- (Optional) NVIDIA GPU for local model inference

### Development Setup

```bash
# Clone the repository
git clone <repo-url>
cd ai-agent-platform

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install dependencies
pip install -e ".[dev]"

# Start infrastructure services
docker-compose up -d

# Run database migrations
alembic upgrade head

# Start development server
uvicorn src.gateway.main:app --reload --port 8000
```

### Docker Development

```bash
# Build and start all services
docker-compose up -d --build

# View logs
docker-compose logs -f api
```

## Architecture

See [docs/architecture.md](docs/architecture.md) for detailed architecture documentation.

## Project Structure

```
ai-agent-platform/
├── src/
│   ├── gateway/       # API Gateway (FastAPI routes, middleware)
│   ├── agent/          # Agent Core Engine (Orchestrator, Planner, Executor)
│   ├── llm/            # LLM Gateway (Router, Adapters, Circuit Breaker)
│   ├── knowledge/      # Knowledge Management (RAG, Vector Store)
│   ├── memory/         # Memory Management (Working, Short-term, Long-term)
│   ├── tools/          # Tool Orchestration (Registry, Executor, Sandbox)
│   ├── security/       # Security & Compliance (Guard, Audit, Permissions)
│   ├── tenant/         # Multi-tenant Management
│   ├── monitoring/     # Observability (Metrics, Tracing, Evaluation)
│   ├── models/         # Data Models (SQLAlchemy + Pydantic)
│   ├── services/       # Business Services
│   ├── channels/       # Channel Adapters (Web, WeCom, DingTalk)
│   └── common/         # Shared Utilities
├── tests/              # Test suites
├── deploy/             # Deployment configs (K8s, Helm, Docker)
├── configs/            # Environment configurations
├── docs/               # Documentation
└── scripts/            # Utility scripts
```

## License

Proprietary. All rights reserved.

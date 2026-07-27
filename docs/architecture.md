# Architecture Documentation

## Overview

The AI Agent Platform is an enterprise-grade system for intelligent customer service. It supports multi-channel access, private deployment, and multi-tenant isolation.

## System Architecture

```
Access Layer → API Gateway → Business Services → Capability Layer → Infrastructure
```

### Layers

1. **Access Layer**: Web Chat, APP SDK, WeCom/DingTalk, REST API, Webhook
2. **API Gateway**: Nginx/Envoy + Auth + Rate Limiting + Circuit Breaking
3. **Business Services**:
   - Session Service: Conversation routing, context management, multi-turn state
   - AI Agent Core Engine: Orchestrator → Planner → Executor → Reflector → Replanner
4. **Capability Layer**:
   - LLM Gateway: Model routing, adapters, circuit breaking, token management
   - Knowledge Management: RAG pipeline, vector storage, hybrid retrieval
   - Memory Management: Working → Short-term → Long-term → Global
   - Tool Orchestration: Registry, execution engine, sandbox
   - Security & Compliance: Input/Output guards, audit logging, RBAC
   - Monitoring: Metrics, tracing, logging, evaluation framework
5. **Infrastructure**: PostgreSQL, Redis, Milvus/Qdrant, MinIO, Kubernetes

## Key Design Decisions

- **LangGraph for Agent loop**: Explicit state machine, human-in-the-loop support
- **vLLM for inference**: PagedAttention, continuous batching, OpenAI-compatible API
- **Hybrid retrieval**: Dense vector + sparse BM25 with RRF fusion
- **Three-tier memory**: Working (Redis), Short-term (Redis), Long-term (PG+Vector)
- **Multi-level rate limiting**: Global + User + Model tiers
- **Offline-first deployment**: All dependencies packaged for air-gapped environments

## Data Flow

```
User Input
  → API Gateway (auth + rate limit)
  → Session Service (load context)
  → Security Guard (input validation)
  → Agent Orchestrator
    → Planner (intent + task decomposition)
    → Executor (ReAct loop with tool calling)
      → LLM Gateway (routing + inference)
      → Tool Executor (knowledge search, ticket creation, etc.)
    → Reflector (quality evaluation)
    → Replanner (strategy adjustment)
  → Security Guard (output validation)
  → Session Service (update memory)
  → User Response
```

## See Also

- [API Reference](api-reference.md)
- [Deployment Guide](deployment.md)
- [Development Guide](development.md)
- [Evaluation Framework](evaluation.md)

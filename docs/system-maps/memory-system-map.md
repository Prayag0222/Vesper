# Memory System — End-to-End Map, File Connections & Debug Guide

## 1. End-to-End Memory Flow (Start to Finish)

```mermaid
flowchart TD
    TURN[app/core/assistant.py<br/>User Turn & Assistant Response] --> CS[app/conversation/service.py<br/>ConversationService]
    CS --> MM[app/memory/manager.py<br/>MemoryManager]
    CS --> MS[app/memory/service.py<br/>MemoryService]

    subgraph "Async Background Persistence (app/memory/workers)"
        MM --> WM[worker_manager.py<br/>BackgroundMemoryWorker]
        WM --> PW[persistence_worker.py<br/>PersistenceWorker]
        WM --> EW[extraction_worker.py<br/>ExtractionWorker]
        WM --> MW[maintenance_worker.py<br/>MaintenanceWorker]
        WM --> EXW[app/experience/worker.py<br/>ExperienceWorker]
    end

    subgraph "Extraction & Storage (app/memory)"
        PW --> MSG[message_store.py<br/>MessageStore]
        EW --> EXT[extractor.py<br/>MemoryExtractor -> Ollama/LLM]
        EXT --> SS[structured_store.py<br/>StructuredMemoryStore]
        EXT --> SV[structured_vectors.py<br/>StructuredVectorStore]
        PW --> VS[vector_store.py<br/>VectorStore]
        MSG --> DB[(database.py<br/>SQLite Schema v16)]
        SS --> DB
        VS --> DB
        SV --> DB
    end

    subgraph "Retrieval & Context Assembly"
        MS --> SRCH[search.py<br/>Hybrid Lexical + Semantic + Recency]
        MS --> STRS[structured_service.py<br/>StructuredMemoryService]
        MS --> TP[time_parser.py<br/>Temporal Query Parser]
        SRCH --> EMB[embeddings.py<br/>Embedding Provider]
        SRCH --> DB
        STRS --> DB
        MS -->|Memory context| TURN
    end

    DB --> BK[backup.py<br/>SQLite Backup]
```

---

## 2. File-to-File Connections

| Layer | File | Connects To | Role |
|---|---|---|---|
| **Facade & Orchestration** | [app/memory/service.py](file:///d:/Edith/app/memory/service.py) | `database.py`, `search.py`, `structured_service.py`, `embeddings.py` | High-level read/write/retrieval API for `EdithAssistant` and `OllamaClient` |
| **Write Coordinator** | [app/memory/manager.py](file:///d:/Edith/app/memory/manager.py) | `BackgroundMemoryWorker`, `MessageStore`, `MemoryExtractor` | Routes foreground turns to non-blocking background workers |
| **SQLite & Schema** | [app/memory/database.py](file:///d:/Edith/app/memory/database.py) | `EDITH_DB_PATH` (`D:/Edith_Data/edith_memory.db`) | Connection management, schema v16 initialization, migrations, WAL/FK pragmas |
| **Episodic Messages** | [app/memory/message_store.py](file:///d:/Edith/app/memory/message_store.py) | `database.py` | Persists and queries conversation messages |
| **Memory Extraction** | [app/memory/extractor.py](file:///d:/Edith/app/memory/extractor.py) | `EDITH_EXTRACTION_MODEL` (via Ollama/LLM), `structured_store.py` | Extracts structured facts/preferences from turns on dedicated model |
| **Structured Memory** | [app/memory/structured_store.py](file:///d:/Edith/app/memory/structured_store.py), [structured_service.py](file:///d:/Edith/app/memory/structured_service.py), [structured_vectors.py](file:///d:/Edith/app/memory/structured_vectors.py) | `database.py`, `embeddings.py` | Stores versioned facts, conflict states, temporal validity, and semantic vectors |
| **Vector & Hybrid Search** | [app/memory/vector_store.py](file:///d:/Edith/app/memory/vector_store.py), [search.py](file:///d:/Edith/app/memory/search.py), [embeddings.py](file:///d:/Edith/app/memory/embeddings.py), [time_parser.py](file:///d:/Edith/app/memory/time_parser.py) | `database.py` | Combines semantic similarity, lexical match, recency, and date filters |
| **Background Workers** | [worker_manager.py](file:///d:/Edith/app/memory/workers/worker_manager.py), [persistence_worker.py](file:///d:/Edith/app/memory/workers/persistence_worker.py), [extraction_worker.py](file:///d:/Edith/app/memory/workers/extraction_worker.py), [maintenance_worker.py](file:///d:/Edith/app/memory/workers/maintenance_worker.py) | `app/main.py` shutdown, `ExperienceWorker` | Thread-safe queues, bounded retries, clean drain on shutdown |
| **Backups** | [app/memory/backup.py](file:///d:/Edith/app/memory/backup.py) | `EDITH_CLOUD_BACKUP_*` | Optional local/cloud-synced SQLite backups |

---

## 3. Where to Change Settings

| Setting | File |
|---|---|
| Database path (`EDITH_DB_PATH`) | [.env](file:///d:/Edith/.env) / [app/core/config.py](file:///d:/Edith/app/core/config.py) |
| Dedicated extraction model & timeout (`EDITH_EXTRACTION_MODEL`, `EDITH_EXTRACTION_TIMEOUT_SECONDS`) | [.env](file:///d:/Edith/.env) / [app/core/config.py](file:///d:/Edith/app/core/config.py) |
| Cloud backup (`EDITH_CLOUD_BACKUP_ENABLED`, `EDITH_CLOUD_BACKUP_DIR`, `EDITH_CLOUD_BACKUP_KEEP`) | [.env](file:///d:/Edith/.env) / [app/core/config.py](file:///d:/Edith/app/core/config.py) |

---

## 4. Manual Debug Checklist

1. **Memory not saving or extraction failing**:
   - Check `EDITH_DB_PATH` is writable and `D:/Edith_Data/` exists.
   - Check `EDITH_EXTRACTION_MODEL` is available in Ollama (`ollama list`).
   - Run `.\.venv\Scripts\python.exe scripts\check_memory.py`.
2. **Database integrity or schema check**:
   - Check SQLite schema version and `PRAGMA integrity_check` via `scripts/check_memory.py`.
3. **Run deterministic memory evaluation & tests**:
   ```powershell
   .\.venv\Scripts\python.exe scripts\evaluate_memory.py
   .\.venv\Scripts\python.exe -m pytest tests/test_memory_evaluation.py tests/test_memory_search_reliability.py tests/test_memory_consolidation.py tests/test_schema_v13_migration.py tests/test_shutdown_worker_reliability.py -q
   ```

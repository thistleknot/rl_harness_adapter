# Hybrid Architecture & Functional Diagram: RL Harness Proxy

- **Traces to:** REQ-1..REQ-22, BUC-001..BUC-004, SUC-001..SUC-006, DEC-001
- **Status:** Draft (Stage 5)

## Legend
- Solid arrow (`-->`): Pipeline flow or read
- Dashed arrow (`-.->`): Write to SQLite / Artifact Store

```mermaid
flowchart LR
    subgraph DB["Lane 0: SQLite & Artifact Store (Instantiation Order)"]
        T_BM["BaseModelProfile\n(Qwopus3.5-4B-v3-MTP / Kestrel-4B-Coder)\n[DEC-001]"]
        T_HC["HarnessConfig\n(harness, opencode, pi, hermes?)\n[REQ-15,18,19,22]"]
        T_OP["OracleModelPolicy\n[REQ-21]"]
        T_AB["AdapterBucket\n[REQ-1,2,3,12,17]"]
        T_TR["Trajectory\n[REQ-4,5,6,7,16]"]
        T_ES["EvalSliceItem\n[REQ-10,20]"]
        T_CR["ConsolidationRun\n[REQ-8,11,14]"]
    end

    subgraph WAKE["Lane 1: Wake / Live Proxy"]
        H["Agent Harness\n[REQ-15]"]
        R["ProxyRouter & BucketClassifier\n(SUC-001) [REQ-1,2,3,16]"]
        SF["StreamForwarder & SchemaValidator\n(SUC-002) [REQ-4,5,7,19,21]"]
        OA["OutcomeAdapter\n(SUC-003) [REQ-6,18]"]
        OR["OpenRouter Oracle\n[REQ-2]"]
        LS["Local GGUF Server\n(llama-server / ollama)\n[REQ-3, DEC-001]"]
    end

    subgraph SLEEP["Lane 2: Sleep / Idle Consolidation"]
        ID["IdleDetector & BatchSampler\n(SUC-004) [REQ-7,8,9,17,21]"]
        TRN["QLoRATrainer (PEFT + KL Anchor)\n(SUC-004) [REQ-9,14]"]
        CNV["GGUFLoRAConverter\n(SUC-005) [DEC-001]"]
        EV["ParityEvaluator\n(SUC-005) [REQ-10,20]"]
        SW["AdapterRegistry Atomic Swap\n(SUC-006) [REQ-11,12,13,14]"]
    end

    H --> R
    T_HC --> R
    T_AB --> R
    R --> OR
    R --> LS
    T_BM --> LS
    OR --> SF
    LS --> SF
    SF --> H
    SF -.-> T_TR
    OA -.-> T_TR
    T_HC --> OA
    T_OP --> SF

    T_TR --> ID
    ID --> TRN
    T_BM --> TRN
    TRN --> CNV
    CNV --> EV
    T_ES --> EV
    EV --> SW
    SW -.-> T_AB
    SW -.-> T_CR
    SW -.-> T_TR
```

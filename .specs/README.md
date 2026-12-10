# RL Harness Proxy — Design Specifications

**Current Disposition (2026-12-09):** Stages 1–8 are authored and indexed in `deliverables.json` (hashes checked by `verify_deliverables.py`). Known gaps: 5 requirements have no test (REQ-2, 11, 13, 17, 21) and train/convert/eval are only tested with injected fakes; see `tasks/tasks.md` OPEN and `validation/validation.md` NOT TESTED. Superseded: "Stages 6–8 pending" (closed by the artifacts below).

## Stage Status & Navigation

| Stage | Artifact | Path | Status |
|---|---|---|---|
| 1 | Requirements Registry (22 reqs) | [requirements.db](reqs/requirements.db) | Complete |
| 1 | Interpretations | [interpretations.md](reqs/interpretations.md) | Complete (updated 2026-12-09) |
| 1 | Premise Review | [premise-review.md](reqs/premise-review.md) | Complete (updated 2026-12-09) |
| 1/2 | Decision: Dual 4B GGUF Models & Serving | [DEC-001-model-and-serving-stack.md](decisions/DEC-001-model-and-serving-stack.md) | Accepted |
| 2 | Business Use Cases (BUC-001..004) | [business_use_cases/](use_cases/business_use_cases/) | Draft |
| 3 | Entity Model | [entity_model.md](model/entity_model/entity_model.md) | Draft |
| 4 | System Use Cases (SUC-001..006) | [system_use_cases/](use_cases/system_use_cases/) | Draft |
| 5 | Hybrid Architecture Diagram | [hybrid-architecture.md](model/diagrams/hybrid-architecture.md) | Draft |
| 1 | User Stories (US-01..22) | [user_stories.md](reqs/user_stories.md) | Draft |
| 5 | Hybrid Diagram render | [hybrid-architecture.svg](model/diagrams/hybrid-architecture.svg) | Draft |
| 6 | Ecore Model (7 entities, DEC-001) | [rl_harness_proxy.ecore](model/ecore/rl_harness_proxy.ecore) | Draft |
| 7 | Generated Classes (`pyecoregen`) | `rl_harness_proxy/generated/model/` | Generated |
| 8 | Tasks | [tasks.md](tasks/tasks.md) | Current |
| 8 | Traceability | [traceability.md](validation/traceability.md) | Current |
| 8 | Validation | [validation.md](validation/validation.md) | Current |

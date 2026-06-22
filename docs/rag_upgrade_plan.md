# RAG Upgrade Plan (Implemented)

## Code Update Plan

1. Add a pre-retrieval stage:
   - Domain classification node
   - Query rewriting node
   - Structural profile extraction (variable/constraint hints)
2. Replace single retrieval with hierarchical retrieval:
   - Try domain-specific vectorstore first (`../vectorstore_domains/<domain>`)
   - Fallback to global vectorstore (`../vectorstore`)
3. Add structural re-ranking:
   - Keep initial vector similarity candidates
   - Re-rank by structural similarity score
4. Add Negative RAG:
   - Retrieve similar infeasible/error cases from local JSON data
   - Inject fixes into model-generation and review prompts
5. Extend workflow state/result logging:
   - Save `domain`, `rewritten_query`, and `structure_profile` per problem

## Data Addition Plan

1. Negative RAG memory
   - File: `rag_data/negative_rag_cases.json`
   - Contains domain, error signature, root cause, and fix summary
2. NL4Opt expansion preparation
   - Standard target schema for future ingestion:
     - `scenario`: natural-language question
     - `math_model`: canonical model/expression
     - `domain`: domain label
     - `structure_tags`: variable and constraint tags
3. Domain-segmented vectorstore layout
   - `../vectorstore_domains/workforce_scheduling`
   - `../vectorstore_domains/transportation`
   - `../vectorstore_domains/production_planning`
   - `../vectorstore_domains/finance`
   - Current code already supports fallback when a segment is missing.

## Execution Status

- [x] Workflow nodes extended for query rewrite + domain classification
- [x] Hierarchical retrieval + structural re-ranking implemented
- [x] Negative RAG retrieval and prompt injection implemented
- [x] Negative case seed data added
- [x] Result schema extended with retrieval metadata

# Vectorstore Build Guide

## 1) Normalize NL4Opt-style data

```bash
python scripts/prepare_nl4opt_data.py --input <raw_nl4opt.json> --output rag_data/nl4opt_normalized.json
```

Output schema:
- `id`
- `scenario`
- `math_model`
- `domain`
- `structure_tags`

## 2) Build global + domain vectorstores

```bash
python scripts/build_domain_vectorstores.py --input rag_data/nl4opt_normalized.json --global-out ../vectorstore --domain-out-root ../vectorstore_domains
```

This creates:
- `../vectorstore`
- `../vectorstore_domains/workforce_scheduling`
- `../vectorstore_domains/transportation`
- `../vectorstore_domains/production_planning`
- `../vectorstore_domains/finance`
- other discovered domains (if present)

## Notes

- Requires `OPENAI_API_KEY` in `.env`.
- Domain folders are created only when at least one record belongs to that domain.
- `langgraph_v5.py` automatically tries domain store first, then falls back to global store.
- You can switch retrieval paths without code edits by setting:
  - `VECTORSTORE_GLOBAL_PATH` (default: `../vectorstore`)
  - `VECTORSTORE_DOMAIN_ROOT` (default: `../vectorstore_domains`)

### Local dry-run test example

```bash
set VECTORSTORE_GLOBAL_PATH=vectorstore_local
set VECTORSTORE_DOMAIN_ROOT=vectorstore_domains_local
python langgraph_v5.py
```

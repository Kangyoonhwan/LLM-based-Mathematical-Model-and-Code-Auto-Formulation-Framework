# LLM-based Mathematical Model and Code Auto-Formulation Framework

An automated framework that takes natural language optimization problem descriptions and produces:
1. A formal MILP (Mixed Integer Linear Programming) mathematical model
2. Executable Gurobi Python code
3. SimPy-based simulation validation of the solution

## Architecture Overview

```
Natural Language Scenario
        ↓
[Node 0] Domain Classification + Query Rewriting
        ↓
[Node 1] Positive RAG (FAISS vector search)
        ↓
[Node 2] Negative RAG (failure case retrieval)
        ↓
[Node 3] MILP Math Model Generation (gpt-4o, CoT)
        ↓
[Node 4] Gurobi Code Generation (gpt-4o-mini)
        ↓
[Node 5] Gurobi Validation
     ↙        ↘
  FAIL        SUCCESS
   ↓              ↓
[Node 4b] fix_code   [Node 7] SimPy Validation
[Node 6] review_model      ↓
        ↑              END
        └──────────────┘ (retry up to 3x)
```

## Key Features

- **Domain-aware RAG**: Classifies the problem domain (workforce scheduling, production planning, transportation, finance) and retrieves domain-specific examples from a FAISS vector store
- **Negative RAG**: Retrieves past failure cases to guide the LLM away from known pitfalls
- **CoT Math Modeling**: Uses a Chain-of-Thought prompt with a 5-step checklist to generate complete and correct MILP models
- **Adaptive retry**: Distinguishes between code bugs (fix code only) and model errors (regenerate math model) for smarter retries
- **SimPy Validation (v8)**: After Gurobi finds an optimal solution, runs a discrete-event simulation to verify feasibility constraints in a time-based environment

## Version History

| Version | Key Change |
|---------|-----------|
| v8 | Added SimPy simulation validation node after Gurobi success |
| v7 | Added Negative RAG, domain-specific vector stores, structure profile re-ranking |

## Project Structure

```
.
├── langgraph_v8.py          # Main workflow (current version)
├── langgraph_v7.py          # Previous version (reference)
├── requirements.txt
├── rag_data/
│   ├── negative_rag_cases.json      # Curated failure/fix cases for Negative RAG
│   ├── nl4opt_normalized.json       # Processed NL4Opt examples for RAG
│   ├── nl4opt_normalized_v2.json    # Processed NL4Opt examples v2
│   ├── nl4opt_schema_template.json  # Schema template
│   └── raw_nl4opt_sample.json       # Raw NL4Opt samples
├── scripts/
│   └── prepare_nl4opt_data.py       # Script to process NL4Opt → RAG format
└── docs/
    └── rag_upgrade_plan.md
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note**: Gurobi requires a valid license. Academic licenses are available free at [gurobi.com](https://www.gurobi.com/academia/academic-program-and-licenses/).

### 2. Configure environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key
EMBED_OPENAI_API_KEY=your_openai_api_key   # can be same as above

# Optional: use local vLLM instead of OpenAI
USE_LOCAL_LLM=false
VLLM_BASE_URL=http://127.0.0.1:8000/v1
VLLM_MODEL=openai/gpt-oss-120b

# Optional: custom vector store paths
VECTORSTORE_GLOBAL_PATH=vectorstore_local
VECTORSTORE_DOMAIN_ROOT=vectorstore_domains_local
```

### 3. Prepare datasets

This project was evaluated on the following datasets from HuggingFace. Download them and place them in a `../workforce_scheduling_data/` directory relative to the project root.

| Dataset | HuggingFace Link | Description |
|---------|-----------------|-------------|
| **NL4Opt** | [nl4opt/nl4opt-competition](https://huggingface.co/datasets/nl4opt/nl4opt-competition) | NLP for linear optimization problems |
| **MAMO** | [mamo-benchmark/mamo](https://huggingface.co/datasets/mamo-benchmark/mamo) | Math modeling benchmark |
| **IndustryOR** | [IndustryOR dataset](https://huggingface.co/datasets) | Industry-level OR problems |

### 4. Build vector store

Build the FAISS vector store from the RAG data before running:

```python
# Example: build from rag_data/nl4opt_normalized_v2.json
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
import json

with open("rag_data/nl4opt_normalized_v2.json") as f:
    docs = json.load(f)
# ... build and save FAISS index
```

### 5. Run

```bash
python langgraph_v8.py
```

## Requirements

- Python 3.10+
- Gurobi 10+ (with valid license)
- OpenAI API key (or local vLLM endpoint)

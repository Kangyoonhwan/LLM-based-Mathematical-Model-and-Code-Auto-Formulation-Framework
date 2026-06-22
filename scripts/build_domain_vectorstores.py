import argparse
import json
import os
from collections import defaultdict
from typing import Dict, Any, List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv


def load_records(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and isinstance(data.get("records"), list):
        return data["records"]
    if isinstance(data, list):
        return data
    raise ValueError("Unsupported JSON format. Expected {'records': [...]} or [...].")


def to_document(record: Dict[str, Any]) -> Document:
    structure_tags = record.get("structure_tags", {})
    content = (
        f"[scenario]\n{record.get('scenario', '')}\n\n"
        f"[math_model]\n{record.get('math_model', '')}\n\n"
        f"[structure_tags]\n{json.dumps(structure_tags, ensure_ascii=False)}"
    )
    metadata = {
        "id": record.get("id", ""),
        "domain": record.get("domain", "general_or"),
        "source": record.get("source", "nl4opt_normalized"),
    }
    return Document(page_content=content, metadata=metadata)


def build_store(documents: List[Document], out_dir: str, embeddings: OpenAIEmbeddings) -> None:
    if not documents:
        return
    os.makedirs(out_dir, exist_ok=True)
    db = FAISS.from_documents(documents, embeddings)
    db.save_local(out_dir)
    print(f"Saved {len(documents)} docs -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build global/domain FAISS vectorstores from normalized OR data.")
    parser.add_argument(
        "--input",
        default="rag_data/nl4opt_normalized.json",
        help="Normalized dataset path ({'records': [...]})",
    )
    parser.add_argument(
        "--global-out",
        default="../vectorstore",
        help="Output path for global vectorstore",
    )
    parser.add_argument(
        "--domain-out-root",
        default="../vectorstore_domains",
        help="Output root for domain vectorstores",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not create FAISS indexes; only create split manifests.",
    )
    args = parser.parse_args()

    load_dotenv()
    records = load_records(args.input)
    if not records:
        raise ValueError("No records found in input data.")

    docs = [to_document(r) for r in records]
    docs_by_domain: Dict[str, List[Document]] = defaultdict(list)
    for doc in docs:
        docs_by_domain[doc.metadata.get("domain", "general_or")].append(doc)

    if args.dry_run:
        os.makedirs(args.global_out, exist_ok=True)
        with open(os.path.join(args.global_out, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({"mode": "dry-run", "count": len(docs)}, f, indent=2, ensure_ascii=False)
        for domain, domain_docs in docs_by_domain.items():
            out_dir = os.path.join(args.domain_out_root, domain)
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {"mode": "dry-run", "domain": domain, "count": len(domain_docs)},
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
            print(f"Prepared {domain}: {len(domain_docs)} docs -> {out_dir}")
        print("Dry-run complete.")
        return

    embeddings = OpenAIEmbeddings()

    # 1) global store
    build_store(docs, args.global_out, embeddings)

    # 2) domain stores
    for domain, domain_docs in docs_by_domain.items():
        out_dir = os.path.join(args.domain_out_root, domain)
        build_store(domain_docs, out_dir, embeddings)

    print("Vectorstore build complete.")


if __name__ == "__main__":
    main()

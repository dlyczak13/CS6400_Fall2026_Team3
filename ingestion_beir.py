"""
ingestion_beir.py: Downloader and parser for BEIR datasets (e.g., SciFact, NFCorpus).
Usage: python3 ingestion_beir.py <dataset_name> <split>
Example: python3 ingestion_beir.py scifact test
"""

import os
import json
import sys
from dataclasses import dataclass, asdict
from typing import List
from beir import util
from beir.datasets.data_loader import GenericDataLoader

# --- Unified Schema Dataclasses ---
@dataclass
class Section:
    section_name: str
    paragraphs: List[str]

@dataclass
class ParsedPaper:
    doc_id: str
    title: str
    abstract: str
    sections: List[Section]


def parse_beir_corpus(dataset_name = "scifact", split = "test"):
    """
    Downloads BEIR dataset, normalizes it, 
    and saves it to a unified JSONL schema.
    Queries and relevance judgements (qrels) for the split are saved alongside.
    """
    print(f"Downloading BEIR dataset: {dataset_name}...")
    url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset_name}.zip"
    
    # Downloads into a local 'datasets' folder
    data_path = util.download_and_unzip(url, "datasets")

    print(f"Loading {dataset_name} ({split}) corpus via BEIR loader...")
    corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split=split)

    output_dir = "data"
    os.makedirs(output_dir, exist_ok = True)
    output_file = os.path.join(output_dir, f"beir_{dataset_name}_{split}_parsed_corpus.jsonl")

    paper_count = 0
    print(f"Normalizing and stream-writing to {output_file}...")
    
    with open(output_file, "w", encoding = "utf-8") as f:
        for doc_id, doc_content in corpus.items():
            title = doc_content.get("title", "")
            text = doc_content.get("text", "")
            
            sections = []
            if text.strip():
                sections.append(Section(
                    section_name="Body",
                    paragraphs=[text.strip()]
                ))

            parsed_paper = ParsedPaper(
                doc_id = str(doc_id),
                title = title.strip(),
                abstract="",
                sections = sections
            )

            f.write(json.dumps(asdict(parsed_paper)) + "\n")
            paper_count += 1

    print(f"Successfully processed and saved {paper_count} documents from BEIR ({dataset_name})!")

    queries_file = os.path.join(output_dir, f"beir_{dataset_name}_{split}_queries.jsonl")
    with open(queries_file, "w", encoding = "utf-8") as f:
        for query_id, query_text in queries.items():
            f.write(json.dumps({"query_id": str(query_id), "text": query_text}) + "\n")

    qrels_file = os.path.join(output_dir, f"beir_{dataset_name}_{split}_qrels.jsonl")
    qrel_count = 0
    with open(qrels_file, "w", encoding = "utf-8") as f:
        for query_id, judged_docs in qrels.items():
            for doc_id, score in judged_docs.items():
                f.write(json.dumps({"query_id": str(query_id), "doc_id": str(doc_id), "score": score}) + "\n")
                qrel_count += 1

    print(f"Saved {len(queries)} queries to {queries_file} and {qrel_count} qrels to {qrels_file}")


def main():
    # Defaults if no arguments provided
    dataset_name = "scifact"
    split = "test"
    
    if len(sys.argv) > 1:
        dataset_name = sys.argv[1].strip().lower()
    if len(sys.argv) > 2:
        split = sys.argv[2].strip().lower()
        
    parse_beir_corpus(dataset_name = dataset_name, split = split)
    print("BEIR ingestion and parsing complete!")


if __name__ == "__main__":
    main()
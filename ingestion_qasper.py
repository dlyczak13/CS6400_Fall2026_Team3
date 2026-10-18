"""
ingestion_qasper.py: Automated downloader, cleaner, and parser for the QASPER dataset.
Usage: python3 ingestion_qasper.py <train | dev | test | all>
"""

import os
import tarfile
import urllib.request
import json
import sys
import re
from dataclasses import dataclass, asdict
from typing import List

# Configuration mapping choices to archives and extracted filenames
DATASET_CONFIG = {
    "train": {
        "url": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
        "archive": "train_dev",
        "json_file": "qasper-train-v0.3.json"
    },
    "dev": {
        "url": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz",
        "archive": "train_dev",
        "json_file": "qasper-dev-v0.3.json"
    },
    "test": {
        "url": "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz",
        "archive": "test",
        "json_file": "qasper-test-v0.3.json"
    }
}

# --- Unified Schema Dataclass ---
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


def is_valid_entry(text: str) -> bool:
    """
    Filters out PDF parsing noise like '1.1em', 
    empty strings, or markdown artifacts.
    """
    if not text or not text.strip():
        return False
    # Check if it's a layout measurement like '1.1em' or '12pt'
    if re.match(r"^\d+(\.\d+)?(em|pt|px)$", text.strip().lower()):
        return False
    # Check if it's just layout symbols
    if text.strip() in [":::", "---", "--", "•"]:
        return False
    return True


def parse_paper(pid, paper) -> ParsedPaper:
    """
    Takes raw QASPER data for a paper and parses it into schema sections & paragraphs.
    """
    paper_id = str(pid)
    title = paper.get('title', '')
    abstract = paper.get('abstract', '')
    text_sections = paper.get('full_text', [])
    
    parsed_sections = []
    
    for section in text_sections:
        raw_section_name = section.get('section_name', '')
        raw_paragraphs = section.get('paragraphs', [])
        
        # Fallback for empty or unlabelled section headers
        if not raw_section_name or not raw_section_name.strip():
            section_name = "Uncategorized"
        elif is_valid_entry(raw_section_name):
            section_name = raw_section_name.strip()
        else:
            continue
            
        cleaned_paragraphs = []
        for p_text in raw_paragraphs:
            if is_valid_entry(p_text):
                cleaned_paragraphs.append(p_text.strip())
        
        if cleaned_paragraphs:
            parsed_sections.append(Section(
                section_name = section_name,
                paragraphs = cleaned_paragraphs
            ))
                
    return ParsedPaper(
        doc_id = paper_id,
        title = title.strip(),
        abstract = abstract.strip(),
        sections = parsed_sections
    )


def process_split(split_name):
    """
    Downloads, extracts, parses, and saves a QASPER split as JSONL.
    """
    config = DATASET_CONFIG[split_name]
    archive_name = config["archive"]
    url = config["url"]
    
    # Ensure datasets directory exists for raw files
    raw_dir = "datasets"
    os.makedirs(raw_dir, exist_ok=True)
    json_filename = os.path.join(raw_dir, config["json_file"])
    
    # Check if JSON file already exists locally
    if not os.path.exists(json_filename):
        tar_filename = os.path.join(raw_dir, f"{archive_name}.tgz")
        print(f"Downloading archive for '{split_name}' split from S3...")
        urllib.request.urlretrieve(url, tar_filename)
        
        print(f"Extracting {tar_filename}...")
        with tarfile.open(tar_filename, "r:gz") as tar:
            tar.extractall(path=raw_dir) # Extract directly into datasets/
        os.remove(tar_filename)
        print("Extraction complete.")
    else:
        print(f"Found local file '{json_filename}', skipping download.")

    print(f"Loading and parsing {json_filename}...")
    with open(json_filename, "r", encoding="utf-8") as f:
        qasper_data = json.load(f)
    
    output_file = f"data/qasper_{split_name}_parsed_corpus.jsonl"
    os.makedirs("data", exist_ok=True)

    paper_count = 0
    # Stream-write line by line using JSON Lines (.jsonl)
    with open(output_file, "w", encoding="utf-8") as f:
        for pid, paper in qasper_data.items():
            parsed_paper_obj = parse_paper(pid, paper)
            # Convert dataclass to dictionary and dump as a single line JSON string
            f.write(json.dumps(asdict(parsed_paper_obj)) + "\n")
            paper_count += 1

    print(f"Successfully saved {paper_count} parsed papers to {output_file}!\n")


def main():
    if len(sys.argv) < 2:
        print("Error: Missing dataset argument.", file = sys.stderr)
        print("Usage: python3 ingestion.py <train | dev | test | all>", file = sys.stderr)
        sys.exit(1)
        
    choice = sys.argv[1].strip().lower()
    
    if choice == "all":
        print("Running ingestion for all QASPER splits (train, dev, test)...\n")
        for split in ["train", "dev", "test"]:
            process_split(split)
    elif choice in DATASET_CONFIG:
        process_split(choice)
    else:
        print(f"Error: Invalid choice '{choice}'.", file = sys.stderr)
        print("Usage: python3 ingestion_qasper.py <train | dev | test | all>", file = sys.stderr)
        sys.exit(1)
        
    print("All requested data ingestion and parsing tasks complete!")

if __name__ == '__main__':
    main()
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from summary2 import main_func
import os
import glob
from tqdm import tqdm
import sys
import json
from pathlib import Path
import shutil
from datetime import datetime
import math
import logging

# ---------- LOGGING SETUP ----------
def setup_logging():
    """Create logs directory and setup comprehensive logging with UTF-8 encoding."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    log_file = log_dir / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    # Clear existing handlers
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    
    # Setup logging to file only (not stderr to avoid interfering with JSON output)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8')
        ]
    )
    
    return logging.getLogger(__name__)

logger = setup_logging()

try:
    logger.info("="*80)
    logger.info("PIPELINE INITIALIZATION")
    logger.info("="*80)
    
    # Load data and models
    logger.info("Loading sara_contracts.xlsx...")
    df_file_link = pd.read_excel('./sara_contracts.xlsx')
    logger.info(f"✅ Loaded {len(df_file_link)} contract records")
    
    logger.info("Loading FAISS index...")
    index = faiss.read_index("contract_tasks.index")
    logger.info(f"✅ Loaded FAISS index with {index.ntotal} vectors")
    
    logger.info("Loading sentence transformer model...")
    embedder = SentenceTransformer("BAAI/bge-large-en-v1.5")
    logger.info("✅ Model loaded successfully")
    
    logger.info("="*80)
    logger.info("INITIALIZATION COMPLETE")
    logger.info("="*80 + "\n")
    
except Exception as e:
    logger.error(f"❌ INITIALIZATION FAILED: {str(e)}", exc_info=True)
    sys.exit(1)


def create_weighted_text(row: pd.Series) -> str:
    FIELD_WEIGHTS = {
        "Task Names": 0.0,
        "Methodologies": 0.2,
        "Tools & Technologies": 0.3,
        "Task Summaries": 0.0,
        "Parent Tasks": 0.5
    }
    weighted_text = []
    for field, weight in FIELD_WEIGHTS.items():
        if field in row and weight > 0:
            value = str(row[field]).strip()
            if value and value != 'nan':
                weighted_text.append(f" {value} " * int(weight * 10))
    return "".join(weighted_text).strip() or "N/A"


def archive_file_safely(src_path: str, archive_root: str):
    """Archive processed file with timestamp if duplicate exists."""
    logger.info(f"Archiving file: {src_path}")
    
    base_name = os.path.basename(src_path)
    sub_dir = os.path.basename(os.path.dirname(src_path))
    archive_dir = os.path.join(archive_root, sub_dir)
    os.makedirs(archive_dir, exist_ok=True)

    dst_path = os.path.join(archive_dir, base_name)
    if os.path.exists(dst_path):
        name, ext = os.path.splitext(base_name)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dst_path = os.path.join(archive_dir, f"{name}_{timestamp}{ext}")
        logger.info(f"Duplicate found, using timestamped name: {os.path.basename(dst_path)}")

    try:
        shutil.move(src_path, dst_path)
        logger.info(f"✅ Archived to: {dst_path}")
    except Exception as e:
        logger.error(f"❌ Failed to archive: {str(e)}")


def process_file(file_path: str, user_id: str) -> dict:
    """Process uploaded file and find similar past performance contracts."""
    base_name = os.path.basename(file_path)
    
    logger.info("\n" + "="*80)
    logger.info(f"PROCESSING FILE: {base_name}")
    logger.info(f"User ID: {user_id}")
    logger.info(f"File path: {file_path}")
    logger.info("="*80)
    
    start_time = datetime.now()
    
    try:
        # Step 1: Setup directories
        logger.info("Step 1: Setting up directories...")
        input_dir = Path(f"./input/{user_id}")
        output_dir = Path(f"./output_gsa/{user_id}")
        os.makedirs(input_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"✅ Input dir: {input_dir}")
        logger.info(f"✅ Output dir: {output_dir}")

        # Step 2: Move/verify file location
        logger.info("Step 2: Verifying file location...")
        user_file_path = os.path.join(input_dir, base_name)
        
        if not os.path.exists(user_file_path):
            logger.info(f"Moving file to: {user_file_path}")
            os.rename(file_path, user_file_path)
            logger.info("✅ File moved successfully")
        else:
            logger.info("✅ File already in correct location")
        
        # Step 3: Run main_func from summary3.py
        logger.info("Step 3: Running main_func (summary3.py)...")
        logger.info("Suppressing main_func output...")
        
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        
        try:
            with open(os.devnull, 'w') as devnull:
                sys.stdout = devnull
                sys.stderr = devnull
                main_func(output_dir=output_dir, input_dir=input_dir)
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
        
        logger.info("✅ main_func completed successfully")

        # Step 4: Find output file
        logger.info("Step 4: Looking for analysis output file...")
        output_files = glob.glob(os.path.join(output_dir, "analysis_*.csv"))
        
        if not output_files:
            logger.error(f"❌ No analysis_*.csv found in {output_dir}")
            return {
                "uploaded_filename": base_name,
                "past_performance_links": [],
                "error": f"No analysis_*.csv found in {output_dir}"
            }
        
        output_file = max(output_files, key=os.path.getmtime)
        logger.info(f"✅ Found output file: {os.path.basename(output_file)}")

        # Step 5: Read and process output
        logger.info("Step 5: Reading analysis output...")
        try:
            df_output = pd.read_csv(output_file, encoding='utf-8')
            logger.info("✅ Read CSV with UTF-8 encoding")
        except UnicodeDecodeError:
            df_output = pd.read_csv(output_file, encoding='latin1')
            logger.warning("⚠️ Read CSV with latin1 encoding (UTF-8 failed)")
        
        logger.info(f"✅ Loaded {len(df_output)} rows from analysis")
        logger.info(f"Columns: {', '.join(df_output.columns.tolist())}")
        
        df_output['File Link'] = df_output['Filename'].apply(
            lambda x: f'./input/{user_id}/{x}' if pd.notna(x) else ''
        )

        # Step 6: Find similar contracts using FAISS
        logger.info("Step 6: Searching for similar past performance contracts...")
        k = 3
        past_performance_links = []
        
        for idx, row in enumerate(df_output.iterrows()):
            row_idx, row_data = row
            logger.info(f"Processing row {idx + 1}/{len(df_output)}...")
            
            query_text = create_weighted_text(row_data)
            logger.debug(f"Query text length: {len(query_text)} chars")
            
            query_embedding = embedder.encode(
                [query_text], 
                convert_to_numpy=True, 
                normalize_embeddings=True,
                show_progress_bar=False
            )
            
            distances, indices = index.search(query_embedding, k)
            
            for i, idx_match in enumerate(indices[0]):
                if idx_match < len(df_file_link):
                    file_link = df_file_link.iloc[idx_match]['File Link']
                    agency_name = df_file_link.iloc[idx_match]['Agency']
                    file_name = df_file_link.iloc[idx_match]['File Name']
                    distance = float(distances[0][i])
                    
                    # Handle NaN values
                    past_performance_links.append({
                        "rank": i + 1,
                        "agency": str(agency_name) if pd.notna(agency_name) else "Unknown Agency",
                        "Name": str(file_name) if pd.notna(file_name) else "Unknown",
                        "link": str(file_link) if pd.notna(file_link) else "#",
                        "distance": distance if not math.isnan(distance) else 0.0
                    })
                    
                    logger.info(f"  Match {i+1}: {file_name} (distance: {distance:.4f})")
        
        logger.info(f"✅ Found {len(past_performance_links)} total matches")

        # Step 7: Archive the processed file
        logger.info("Step 7: Archiving processed file...")
        archive_file_safely(user_file_path, archive_root="./archive")

        # Calculate processing time
        elapsed_time = (datetime.now() - start_time).total_seconds()
        logger.info(f"\n{'='*80}")
        logger.info(f"PROCESSING COMPLETE")
        logger.info(f"File: {base_name}")
        logger.info(f"Total time: {elapsed_time:.2f} seconds")
        logger.info(f"Matches found: {len(past_performance_links)}")
        logger.info(f"{'='*80}\n")

        return {
            "uploaded_filename": base_name,
            "past_performance_links": past_performance_links
        }
        
    except Exception as e:
        logger.error(f"\n{'='*80}")
        logger.error(f"❌ PROCESSING FAILED")
        logger.error(f"File: {base_name}")
        logger.error(f"Error: {str(e)}")
        logger.error(f"{'='*80}\n", exc_info=True)
        
        return {
            "uploaded_filename": base_name,
            "past_performance_links": [],
            "error": f"Processing failed: {str(e)}"
        }


if __name__ == "__main__":
    logger.info("\n" + "#"*80)
    logger.info("PIPELINE SCRIPT STARTED")
    logger.info(f"Command: {' '.join(sys.argv)}")
    logger.info("#"*80 + "\n")
    
    if len(sys.argv) > 1:
        file_path = os.path.normpath(sys.argv[1]).replace("\\", "/")
        logger.info(f"Input file path: {file_path}")
        
        user_id = file_path.split("/")[-2]
        logger.info(f"Extracted user_id: {user_id}")
        
        output_data = process_file(file_path, user_id)
        
        # Print JSON to stdout - DO NOT TOUCH THIS
        print(json.dumps(output_data))
        
        logger.info("\n" + "#"*80)
        logger.info("PIPELINE SCRIPT COMPLETED")
        logger.info("#"*80 + "\n")
        
        sys.exit(0)
    else:
        logger.error("❌ No file path provided")
        print(json.dumps({"error": "No file path provided"}))
        sys.exit(1)
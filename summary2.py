import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import List, Dict
from dotenv import load_dotenv
import pdfplumber
import pandas as pd
import json
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import random
import requests
from collections import defaultdict

# Suppress warnings
warnings.filterwarnings("ignore")

load_dotenv()
# Fix for Unicode encoding issues on Windows console
if os.name == 'nt':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

# ---------- CONFIGURATION ----------
class Config:
    # Add your OpenRouter API keys here
    OPENROUTER_API_KEY_A = os.getenv("OPEN_API_KEY_A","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")
    OPENROUTER_API_KEY_B = os.getenv("OPEN_API_KEY_B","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")

    # Model selection (you can change this)
    MODEL = "mistralai/devstral-2512:free"
    
    # Processing settings
    PAGES_PER_CHUNK = 6
    MAX_RETRIES = 6
    TIMEOUT = 10

OPENROUTER_API_KEYS = {
    "Account A": Config.OPENROUTER_API_KEY_A,
    "Account B": Config.OPENROUTER_API_KEY_B
}

# ---------- LOGGING SETUP ----------
def setup_logging():
    """Create logs directory and setup comprehensive logging with UTF-8 encoding."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    log_file = log_dir / f"rfp_analyzer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.getLogger().handlers = []
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__), log_file

logger, log_file = setup_logging()

# Batched logging queue
log_queue = []

def write_logs_batch():
    """Write all queued logs at once after processing."""
    if not log_queue:
        return
    
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"\n{'='*100}\n")
        f.write(f"BATCH LOG - {datetime.now()}\n")
        f.write(f"{'='*100}\n\n")
        
        for entry in log_queue:
            if 'error' in entry:
                f.write(f"❌ ERROR - {entry['chunk']}: {entry.get('error', 'Unknown')}\n")
            elif 'items' in entry:
                f.write(f"✅ {entry['chunk']} ({entry['account']}): "
                       f"{entry['items']} items extracted\n")
            else:
                f.write(f"📤 {entry['chunk']} -> {entry['account']}\n")
    
    log_queue.clear()

# ---------- FILE READING ----------
def read_file(file_path: Path) -> str:
    """Read file content with page markers for PDFs."""
    try:
        if file_path.suffix.lower() == ".txt":
            return file_path.read_text(encoding="utf-8")
        
        elif file_path.suffix.lower() == ".pdf":
            full_text = ""
            with pdfplumber.open(file_path) as pdf:
                total_pages = len(pdf.pages)
                for page_num, page in enumerate(pdf.pages):
                    full_text += f"\n--- PAGE {page_num + 1} / {total_pages} ---\n"
                    page_text = page.extract_text()
                    if page_text:
                        full_text += page_text + "\n"
                    
                    tables = page.extract_tables()
                    if tables:
                        full_text += "\n[TABLE_START]\n"
                        for table in tables:
                            for row in table or []:
                                if row and any(cell and cell.strip() for cell in row):
                                    row_text = " | ".join(
                                        cell.strip().replace("\n", " ") if cell else "[EMPTY]"
                                        for cell in row
                                    )
                                    full_text += f"{row_text}\n"
                        full_text += "[TABLE_END]\n"
            
            combined_text = full_text.strip().replace("\r", "")
            combined_text = combined_text.encode('ascii', 'ignore').decode('ascii')
            return combined_text
        
        else:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")
    
    except Exception as e:
        logger.error(f"Failed to read file: {e}")
        return ""

def clean_text(text: str) -> str:
    """Clean text by removing irrelevant sections."""
    if not text:
        return ""
 
    # Remove content after certain sections
    match = re.search(
        r"(Bibliography|Staffing Requirements|Transition Planning|Contract Deliverables|KEY PERSONNEL AND SKILLS)",
        text, re.IGNORECASE
    )
    if match:
        text = text[:match.start()]
 
    # Normalize dashes
    text = text.replace("–", "-").replace("—", "-")
 
    # Remove footer-style page numbers ONLY (not PAGE markers)
    text = re.sub(r'(?m)^\s*Page\s+\d+\s+(?:of\s+\d+)?\s*$', '', text, flags=re.IGNORECASE)
 
    # Normalize spaces and preserve newlines
    lines = text.split('\n')
    cleaned_lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in lines]
    cleaned_text = '\n'.join(line for line in cleaned_lines if line)
 
    return cleaned_text

# ---------- CHUNKING ----------
def split_into_page_chunks(text: str, pages_per_chunk: int = 6) -> List[str]:
    """Split into chunks of N pages."""
    lines = text.split('\n')
    chunks = []
    current_chunk_lines = []
    page_count = 0
    total_pages = text.count('--- PAGE ')
    
    for line in lines:
        current_chunk_lines.append(line)
        if '--- PAGE ' in line:
            page_count += 1
            if page_count >= pages_per_chunk:
                chunks.append('\n'.join(current_chunk_lines))
                current_chunk_lines = []
                page_count = 0
    
    if current_chunk_lines:
        chunks.append('\n'.join(current_chunk_lines))
    
    logger.info(f"Document split: {total_pages} pages → {len(chunks)} chunks ({pages_per_chunk} pages/chunk)")
    
    return chunks

# ---------- CONTEXT EXTRACTION ----------
def extract_smart_context(prev_result: Dict, prev_chunk: str) -> str:
    """Extract smart context from previous results."""
    context_parts = []
    
    if prev_result.get("Items"):
        last_items = prev_result["Items"][-2:]
        for item in last_items:
            context_parts.append(
                f"{item.get('Type', 'Item')}: {item.get('Name', '')} "
                f"({item.get('Parent Task', '')})"
            )
    
    if prev_chunk:
        context_parts.append(f"...{prev_chunk[-200:].strip()}")
    
    return " | ".join(context_parts)

# ---------- REGEX PATTERNS ----------
COMBINED_PATTERNS = [
    r'^\s*[A-Za-z]\.\d+\s+[A-Za-z][^\n]{3,}',
    r'^\s*[C]\.(?:\d+)*[ \t]+[A-Z][^\n:]{5,}',
    r'^\s*\d+\.\d+\.?\s+[A-Za-z][^\n]{5,}',
    r'^\s*\d+\.\s+[A-Za-z][^\n]{5,}',
    r'^\s*(?:[A-Za-z]\.)?\d+(?:\.\d+)+\s+[A-Za-z][^\n]{3,}',
    r'^\s*\|?\s*[C]\.(?:\d+)*[ \t]+[A-Z][^\n:]{5,}',
    r'^\s*(?:[A-Z]\.|(?:Subtask|\d+\.)+\s*[A-Za-z])[^\n]{5,}(?=\s|$|\n(?:\s*\d+\.|$))',
    r'^\s*(?:[A-Z]\.|(?:Subtask|\d+\.)+\s*[A-Za-z])[^\n]{3,}(?=\s|$|\n(?:\s*\d+\.|$))',
    r'^\s*Task\s+\d+\s*(?:[:-]?\s*)[A-Za-z][^\n]*',
    r'(\d\.\d+\s+TASK\s+\d+.*?)(?=Subtask|\d\.\d+\s+TASK|\n\d+\s|$)',
    r'^\s*\d+\.\s+[A-Za-z][^\n]{5,}(?:\n\s*[a-z]\.\s+[A-Za-z][^\n]*)*',
    r'(Subtask\s+\d+\.\d+.*?)(?=Subtask|\d\.\d+\s+TASK|\n\d+\s|$)',
    r'^\s*\d+\)\s*Task\s+\d+\s*:\s+[A-Za-z][^\n]*',
    r'^\s*Task\s+\d+\s*-\s+[A-Za-z][^\n]{5,}',
    r'(?i)^\s*TASK\s+\d+[\.:]?\s+[0-9A-Z][^\n]{5,}',
    r'^\s*TASK\s+\d+\s+[0-9A-Za-z][^\n]{5,}',
    r'^\s*Subtask\s+\d+(?:\.\d+[a-zA-Z]?)?\s+[A-Za-z][^\n]{5,}',
    r'(Kick-Off Meeting|Meeting Minutes|Weekly Status Report|Monthly Status Report|Task Schedule/Work Breakdown Structure)',
    r'^[A-Z]\.[ \t]+[A-Z][^\n]+',
    r'^\s*[IVXLCDM]+\.\s+[A-Za-z][^\n]{5,}',
    r'^\s*[A-Z]\.\s+[A-Za-z][^\n]{5,}(?:\s*\.\d+\.\s*[A-Za-z][^\n]*)*',
    r'^\s*\[\d+(?:\.\d+)?\]\s+[A-Za-z][^\n]{5,}',
    r'^\s*Section-\d+(?:\.\d+)?\s*:\s+[A-Za-z][^\n]{5,}',
    r'^\s*\(\d+(?:\.\d+)?\)\s+[A-Za-z][^\n]{5,}',
    r'^\s*Sec\.\s*(?:[A-Z]|\d+(?:\.\d+)?)\s+[A-Za-z][^\n]{5,}',
    r'^\s*\d+(?:\.\d+)+\s+[A-Za-z][^\n]{3,}',
    r'^\s*\d+(?:-\d+)+[ \t]+[A-Za-z][^\n]{5,}',
    r'^\s*SECTION\s+[A-Z]+\s*[:\-]\s+[A-Z][^\n]{5,}',
    r'^\s*(?:[IVXLCDM]+\.)\s+[A-Z][^\n]{5,}',
    r'^\s*Step\s+\d+\s*[:\-]\s+[A-Z][^\n]{5,}',
    r'^\s*Module\s+\d+\s*[--]\s+[A-Z][^\n]{5,}',
    r'^\s*Phase\s+\d+\s*[:\-]\s+[A-Z][^\n]{5,}',
    r'^\s*Deliverable\s+\d+(\.\d+)*\s*[-:]\s+[A-Z][^\n]{5,}',
    r'^\s*Milestone\s+[A-Z0-9]+(?:\.\d+)?\s*[-:]\s+[A-Z][^\n]{5,}',
    r'^\s*Activity\s+\d+(\.\d+)?\s*[-:]\s+[A-Z][^\n]{5,}',
    r'^\s*Workstream\s+\d+\s*[:\-]\s+[A-Z][^\n]{5,}',
    r'(?i)^\s*work\s*stream\s*[A-Za-z0-9]+\s*[:\-]\s+[A-Z][^\n]{5,}'
]
COMPILED_COMBINED_PATTERNS = [re.compile(p, re.MULTILINE | re.IGNORECASE) for p in COMBINED_PATTERNS]

# ---------- FILTERS ----------
MIN_CHARS = 15
MAX_CHARS = 220
TASK_NUMBER_PATTERN = re.compile(r'^\s*\d{1,4}(\.\d{1,4})*\b')
ADMIN_BULLET_PATTERN = re.compile(r'^\s*(\(\d+\)|\d+\)|[a-zA-Z][\.\)])\s+')
ADMIN_KEYWORDS = re.compile(
    r'\b(ipp|invoice|registration|privacy act|far|dfars|notice|government information|'
    r'security requirements|payment|contracting officer|cor|pco|cao|ta)\b',
    re.IGNORECASE
)

def unified_task_filter(headings_with_pages: List[Dict[str, any]]) -> List[Dict[str, any]]:
    """Unified deterministic filter for task extraction."""
    results = []

    for item in headings_with_pages:
        line = item['heading'].strip()
        if not line:
            continue

        if ADMIN_BULLET_PATTERN.match(line):
            continue

        if ADMIN_KEYWORDS.search(line):
            continue

        if len(line) < MIN_CHARS or len(line) > MAX_CHARS:
            continue

        if not TASK_NUMBER_PATTERN.match(line):
            continue

        results.append(item)
    
    logger.info(f"Deterministic filter: {len(headings_with_pages)} → {len(results)} headings")
    
    return results

def extract_headings_with_regex(text: str) -> List[Dict[str, any]]:
    """Extract headings with regex and map to page numbers."""
    lines = text.split('\n')
    headings_with_pages = []
    current_page = None
    
    for line in lines:
        page_match = re.search(r'--- PAGE (\d+) / \d+ ---', line)
        if page_match:
            current_page = int(page_match.group(1))
            continue
        
        if current_page is not None:
            stripped_line = line.strip()
            if not stripped_line:
                continue
            
            for pattern in COMPILED_COMBINED_PATTERNS:
                match = pattern.match(stripped_line)
                if match:
                    heading = match.group(0).strip()
                    if heading and current_page:
                        headings_with_pages.append({'heading': heading, 'page': current_page})
                    break
    
    # Deduplicate
    seen = set()
    unique_headings_with_pages = []
    for item in headings_with_pages:
        if item['heading'] not in seen:
            seen.add(item['heading'])
            unique_headings_with_pages.append(item)
    
    return unique_headings_with_pages

def filter_headings_with_ai(headings_with_pages: List[Dict[str, any]], model: str) -> List[Dict[str, any]]:
    """Use AI to verify which headings are actual tasks or deliverables."""
    headings_text = '\n'.join(f"{item['heading']} (page {item['page']})" for item in headings_with_pages)
    
    prompt = f"""
You are reviewing lines extracted via REGEX from a Government
RFP / RFQ / RFA / Solicitation / SOW document. Each line is in format "HEADING (page X)".

Your job is to FILTER this list and KEEP ALL VALID CONTRACTOR TASKS
AND DELIVERABLE HEADINGS.

You must ONLY decide whether to KEEP or REMOVE each line.
DO NOT rewrite, summarize, infer, or normalize text. Preserve the exact heading and page.

Cross-check all task headings against the document context implied by pages.
Remove unnecessary or non-task headings (e.g., admin, compliance, non-contractor duties).

==================================================
CRITICAL UNDERSTANDING (VERY IMPORTANT)
==================================================

In Government solicitations:

• Tasks are often written as FULL SENTENCES
• Tasks frequently include obligation language such as:
  "The Contractor shall", "shall perform", "shall provide", "shall ensure"
• Tasks may include frequency, timing, tools, or conditions
• Tasks may appear in narrative text or table-converted text

👉 If a line DEFINES WHAT THE CONTRACTOR MUST DO,
it IS A VALID TASK — even if written as a sentence.

==================================================
KEEP A LINE IF IT MATCHES ANY OF THE FOLLOWING
==================================================

-------------------------
TYPE 1 — Parent Task Areas
-------------------------
• High-level task or scope sections
• Usually numbered (but not always)

Examples:
• 3.0 Tasks
• 5.1 Project Management
• 5.3 Development, Modernization, and Enhancements (DME)
• 11.1 Transition-In

-------------------------
TYPE 2 — Numbered Contractor Tasks (MOST IMPORTANT)
-------------------------
• Numbered like:
  3.1, 3.2, 3.10, 5.1.4, etc.
• MAY be written as sentences
• MAY include "shall" language
• MAY include execution details

Examples that MUST be KEPT:
• "3.1 Design, enhance and maintain databases. The Contractor shall..."
• "3.10 Perform database server migrations..."
• "5.1.2 Master Project Schedule Updates shall be completed"

-------------------------
TYPE 3 — Subtasks / Activities
-------------------------
• Meetings, reports, development, operations, support
• Includes task + frequency or condition text

Examples:
• Weekly Status Report
• Monthly Status Report (MSR)
• Data Integration
• Risk/Issue Log

-------------------------
TYPE 4 — Deliverables / CDRLs
-------------------------
• CDRL references
• Reporting deliverables
• Output artifacts

Examples:
• 3.4 CDRL A001 The contractor shall build, maintain, and provide...
• 3.12 CDRL A003 The contractor shall provide a monthly report...

-------------------------
TYPE 5 — Table-Derived Task Rows
-------------------------
• Lines extracted from tables that describe contractor work
• Often include verification, frequency, or observation text

Examples:
• "3.1 Databases - Production databases backed up..."
• "3.10 Database Server - Perform up to six (6) database server..."

==================================================
STRICT EXCLUSION RULES (REMOVE ONLY IF CLEAR)
==================================================

REMOVE a line ONLY if it clearly represents:

• Government roles or oversight duties (COR, PCO, CAO, TA)
• FAR / DFARS / policy citations
• Contract administration responsibilities
• Payment, invoicing, or acceptance authority text
• Security policy explanations
• Evaluation criteria or surveillance descriptions
• Scope-only headers with no contractor action
• Section headers like:
  - Section B – Supplies or Services
  - Section C – Descriptions and Specifications

Examples to REMOVE:
• "The COR is responsible for..."
• "The PCO is responsible for..."
• "FAR 42.302..."
• Administrative duty lists
• Monitoring or review-only responsibilities

==================================================
SAFETY RULES (MANDATORY)
==================================================

• DO NOT remove a task because it is a sentence
• DO NOT remove a task because it includes "shall"
• DO NOT remove a task because it includes timing or frequency
• DO NOT deduplicate or merge similar tasks
• If unsure → KEEP the task

==================================================
OUTPUT FORMAT (MANDATORY)
==================================================

• Output ONLY the kept task/deliverable lines with page
• Format: EXACT_HEADING (page X)
• One line per entry
• Preserve original text EXACTLY
• No explanations
• No bullets
• No added numbering

==================================================
LINES TO FILTER
==================================================

HEADINGS TO FILTER:
{headings_text}
"""
    
    api_key = OPENROUTER_API_KEYS["Account A"]
    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 4000
            },
            timeout=60
        )
        
        if response.status_code != 200:
            logger.error(f"AI filter error: {response.text}")
            return headings_with_pages
        
        content = response.json()['choices'][0]['message']['content'].strip()
        
        # Parse back to dicts
        verified = []
        for line in content.split('\n'):
            line = line.strip()
            if line:
                match = re.match(r'^(.*)\s*\(page\s*(\d+)\)$', line)
                if match:
                    heading, page = match.group(1).strip(), int(match.group(2))
                    verified.append({'heading': heading, 'page': page})
        
        logger.info(f"AI filter: {len(headings_with_pages)} → {len(verified)} headings")
        return verified
        
    except Exception as e:
        logger.error(f"AI filter exception: {str(e)}")
        return headings_with_pages

def slice_task_section(cleaned_text: str, filtered_headings_with_pages: List[Dict[str, any]]) -> str:
    """Slice cleaned text to only pages from first to last AI-filtered task heading."""
    if not filtered_headings_with_pages:
        logger.info("No filtered headings - using full document")
        return cleaned_text
    
    pages = [item['page'] for item in filtered_headings_with_pages if 'page' in item]
    
    if not pages:
        logger.warning("No pages in filtered headings - using full text")
        return cleaned_text
    
    start_page = min(pages)
    end_page = max(pages)
    
    logger.info(f"Task section: pages {start_page} to {end_page}")
    
    lines = cleaned_text.split('\n')
    sliced_lines = []
    current_page = None
    include = False
    
    for line in lines:
        page_match = re.search(r'--- PAGE (\d+) / \d+ ---', line)
        if page_match:
            current_page = int(page_match.group(1))
            if start_page <= current_page <= end_page:
                include = True
                sliced_lines.append(line)
            else:
                include = False
                if current_page > end_page:
                    break
        elif include:
            sliced_lines.append(line)
    
    return '\n'.join(sliced_lines).strip() + '\n'

# ---------- RETRY DECORATOR ----------
def retry_with_exponential_backoff(func, max_retries=6, initial_wait=1.0):
    def wrapper(*args, **kwargs):
        num_retries = 0
        wait_time = initial_wait
        while num_retries <= max_retries:
            try:
                return func(*args, **kwargs)
            except requests.exceptions.RequestException as e:
                if num_retries == max_retries:
                    raise
                num_retries += 1
                wait_time = wait_time * 2 * (random.random() + 0.5)
                logger.warning(f"API error: {e}. Retrying in {wait_time:.2f}s ({num_retries}/{max_retries})")
                time.sleep(wait_time)
    return wrapper

@retry_with_exponential_backoff
def make_api_call(url: str, headers: Dict, json_data: Dict, timeout: int):
    return requests.post(url, headers=headers, json=json_data, timeout=timeout)

# ---------- API EXTRACTION ----------
def extract_with_api(text_chunk: str, chunk_name: str, api_account: str, api_key: str, 
                     model: str, context_from_previous: str = "") -> Dict:
    """Extract items from the document section."""
    
    context_section = ""
    if context_from_previous:
        context_section = f"""
CONTEXT FROM PREVIOUS CHUNK (for continuity):
{context_from_previous}

---
"""
    
    prompt = f"""{context_section}You are an expert proposal analyst. Extract ALL tasks and deliverables from the document section below.

For each item (task or deliverable), extract:
- Type: "Task" or "Deliverable"
- Name: Brief name/description (5-10 words max)
- Parent Task: Exact section/parent name
- Methodology: Agile SDLC / Custom / ITIL / (not specified change it to Agile SDLC)
- Tools & Technologies: List all relevant tools, software, platforms, programming languages, frameworks, standards, or technologies explicitly mentioned or clearly implied (Format: comma-separated values)
- Task Summary: 3-4 sentences with content concise
 
Return ONLY JSON (no markdown, no extra text):
 
{{
  "Items": [
    {{
      "Type": "Task" or "Deliverable",
      "Name": "...",
      "Parent Task": "...",
      "Methodology": "..." (tasks only),
      "Tools & Technologies": "...",
      "Summary": "..."
    }}
  ]
}}

DOCUMENT SECTION:
{text_chunk}
"""
    
    log_queue.append({
        'time': time.time(),
        'chunk': chunk_name,
        'account': api_account
    })
    
    try:
        response = make_api_call(
            url="https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json_data={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
                "max_tokens": 8000
            },
            timeout=Config.TIMEOUT
        )
        
        if response.status_code != 200:
            error_msg = f"Status {response.status_code}"
            log_queue.append({'chunk': chunk_name, 'error': error_msg})
            return {"Items": []}
        
        result = response.json()
        content = result['choices'][0]['message']['content'].strip()
        
        parsed = fast_parse_json(content)
        
        log_queue.append({
            'chunk': chunk_name,
            'account': api_account,
            'items': len(parsed.get("Items", []))
        })
        
        return parsed
    
    except Exception as e:
        log_queue.append({'chunk': chunk_name, 'error': str(e)})
        return {"Items": []}

# ---------- JSON PARSING ----------
def fast_parse_json(content: str) -> Dict:
    try:
        parsed = json.loads(content)
        return ensure_structure(parsed)
    except:
        pass
    
    content_clean = re.sub(r'```json\s*|\s*```', '', content).strip()
    try:
        parsed = json.loads(content_clean)
        return ensure_structure(parsed)
    except:
        pass
    
    json_match = re.search(r'\{[\s\S]*\}', content)
    if json_match:
        try:
            parsed = json.loads(json_match.group())
            return ensure_structure(parsed)
        except:
            pass
    
    return {"Items": []}

def ensure_structure(parsed: Dict) -> Dict:
    if "Items" not in parsed:
        parsed["Items"] = []
    return parsed

# ---------- PROCESSING FUNCTION ----------
def process_file(file_path: Path, model: str) -> List[Dict]:
    """Process file and return list of items (tasks + deliverables combined)."""
    
    start_time = time.time()
    
    logger.info(f"\n{'#'*100}")
    logger.info(f"# Processing: {file_path.name}")
    logger.info(f"# Timestamp: {datetime.now()}")
    logger.info(f"{'#'*100}\n")

    full_text = read_file(file_path)
    if not full_text:
        logger.error("Failed to read file")
        return []
    logger.info(f"✅ Document read: {len(full_text)} chars")

    cleaned_text = clean_text(full_text)
    logger.info(f"✅ Document cleaned")

    headings_with_pages = extract_headings_with_regex(cleaned_text)
    logger.info(f"✅ Extracted {len(headings_with_pages)} regex headings")

    deterministic_headings = unified_task_filter(headings_with_pages)
 
    filtered_headings = filter_headings_with_ai(deterministic_headings, model)

    task_section_text = slice_task_section(cleaned_text, filtered_headings)

    chunks = split_into_page_chunks(task_section_text, Config.PAGES_PER_CHUNK)
    if not chunks:
        logger.error("Failed to split document")
        return []
    
    accounts = list(OPENROUTER_API_KEYS.keys())
    results = [None] * len(chunks)
    
    log_queue.clear()
    
    for i in range(0, len(chunks), 2):
        chunk_pairs = []
        for j in range(2):
            idx = i + j
            if idx < len(chunks):
                chunk_pairs.append((idx, chunks[idx]))
        
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = []
            
            for pair_idx, (chunk_idx, chunk) in enumerate(chunk_pairs):
                api_account = accounts[pair_idx % 2]
                api_key = OPENROUTER_API_KEYS[api_account]
                chunk_name = f"Chunk{chunk_idx+1:03d}"
                
                context = ""
                if chunk_idx > 0 and results[chunk_idx - 1]:
                    context = extract_smart_context(results[chunk_idx - 1], chunks[chunk_idx - 1])
                
                future = executor.submit(
                    extract_with_api,
                    chunk, chunk_name, api_account, api_key, model, context
                )
                futures.append((chunk_idx, future))
            
            for chunk_idx, future in futures:
                results[chunk_idx] = future.result()
        
        time.sleep(1.0)  # Rate limiting
    
    write_logs_batch()
    
    # Combine all items
    all_items = []
    seen_items = set()
    
    for result in results:
        for item in result.get("Items", []):
            item_key = (
                item.get("Type", ""),
                item.get("Name", ""),
                item.get("Parent Task", ""),
                item.get("Summary", "")
            )
            if item_key not in seen_items:
                seen_items.add(item_key)
                all_items.append({
                    "Filename": file_path.name,
                    "Name": item.get("Name", ""),
                    "Parent Task": item.get("Parent Task", ""),
                    "Methodology": item.get("Methodology", ""),
                    "Tools & Technologies": item.get("Tools & Technologies", ""),
                    "Summary": item.get("Summary", "")
                })
    
    elapsed = round(time.time() - start_time, 2)
    
    logger.info(f"\n{'#'*100}")
    logger.info(f"# PROCESSING COMPLETE")
    logger.info(f"# Time: {elapsed}s | Chunks: {len(chunks)} | Items: {len(all_items)}")
    logger.info(f"{'#'*100}\n")
    
    return all_items

# ---------- MAIN FUNCTION ----------
def main_func(input_dir, output_dir):
    """Main processing function."""
    start_time = time.time()
    
    input_folder = input_dir
    output_folder = output_dir
    output_folder.mkdir(parents=True, exist_ok=True)
    
    # Get all PDF and TXT files
    files = list(input_folder.glob("*.pdf")) + list(input_folder.glob("*.txt"))
    
    if not files:
        return
    
    
    all_items = []
    
    for file_idx, file in enumerate(files, 1):  
        items = process_file(file, Config.MODEL)
        all_items.extend(items)
    
    if not all_items:
        return
    
    # Create detailed DataFrame
    df_detailed = pd.DataFrame(all_items)
    
    # Create aggregated single-row output
    aggregated_row = {
        "Filename": "; ".join(sorted(set(df_detailed["Filename"]))),
        "Task Names": " | ".join(sorted(set(df_detailed["Name"]))),
        "Parent Tasks": " | ".join(sorted(set(df_detailed["Parent Task"]))),
        "Methodologies": ", ".join(sorted(set(m for m in df_detailed["Methodology"] if m and m.strip()))),
        "Tools & Technologies": ", ".join(sorted(set(
            tool.strip() 
            for tools in df_detailed["Tools & Technologies"] 
            if tools and tools.strip()
            for tool in str(tools).split(",")
            if tool.strip()
        ))),
        "Task Summaries": " | ".join(sorted(set(df_detailed["Summary"])))
    }
    
    df_aggregated = pd.DataFrame([aggregated_row])
    
    output_file = output_folder / f"analysis_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    
    try:
        # Save both detailed and aggregated versions
        df_aggregated.to_csv(output_file, index=False, encoding='utf-8-sig')
        logger.info(f"✅ Output saved to: {output_file}")

    except Exception as e:
        logger.error(f"Failed to save output: {str(e)}")

    
    total_time = time.time() - start_time
    logger.info(f"Total processing time: {round(total_time, 2)} seconds")

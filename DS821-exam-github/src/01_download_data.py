"""
Step 01: Download the FNSPID news file and price archive from Hugging Face.

Course link: L1 s. 6 and 26 (free data and tools, Colab), L1 s. 27-28 (relative
paths, run from main).

Input:  nothing (downloads from huggingface.co/datasets/Zihan1004/FNSPID)
Output: data/raw/Stock_news/All_external.csv   (~5.7 GB)
        data/raw/Stock_price/full_history.zip  (~0.6 GB)
        outputs/01_download_log.json

Free and public, no account needed. The download resumes if it is interrupted:
just run the script again. Files that are already there are not downloaded again.

Run from the repository root:  python src/01_download_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # find config.py

from huggingface_hub import hf_hub_download

import config
from text_utils import write_log


def download(filename):
    """Download one file from the FNSPID dataset repo into data/raw/."""
    print(f"Downloading {filename} ... (this can take a while)")
    path = hf_hub_download(repo_id=config.HF_REPO_ID, filename=filename,
                           repo_type="dataset", local_dir=config.RAW_DIR)
    size_gb = Path(path).stat().st_size / 1e9
    print(f"  done: {path} ({size_gb:.2f} GB)")
    return {"file": filename, "path": str(path), "size_gb": round(size_gb, 3)}


if __name__ == "__main__":
    files = [download(config.HF_NEWS_FILE), download(config.HF_PRICE_FILE)]
    write_log(config.OUTPUT_DIR / "01_download_log.json", {"files": files})

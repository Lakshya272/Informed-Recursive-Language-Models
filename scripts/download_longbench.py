import os
import sys
import time
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/THUDM/LongBench-v2/resolve/main/data.json"
TARGET_DIR = Path("data/longbench_v2")
TARGET_DIR.mkdir(parents=True, exist_ok=True)
TARGET_FILE = TARGET_DIR / "data.json"
TEMP_FILE = TARGET_DIR / "data.json.tmp"


def download():
    if TARGET_FILE.exists() and TARGET_FILE.stat().st_size > 400 * 1024 * 1024:
        print(f"File already exists: {TARGET_FILE} ({TARGET_FILE.stat().st_size / 1e6:.1f} MB)")
        return

    print(f"Downloading LongBench-v2 data.json from {URL}...")
    headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(URL, headers=headers)

    start_time = time.time()
    with urllib.request.urlopen(req) as resp, open(TEMP_FILE, "wb") as f:
        total_size = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024  # 1MB chunks
        last_print = 0

        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last_print > 3 or downloaded == total_size:
                pct = (downloaded / total_size * 100) if total_size else 0
                speed = (downloaded / (1024 * 1024)) / (now - start_time) if (now - start_time) > 0 else 0
                print(f"Downloaded {downloaded / 1e6:6.1f} / {total_size / 1e6:6.1f} MB ({pct:5.1f}%) | {speed:4.1f} MB/s")
                last_print = now

    TEMP_FILE.rename(TARGET_FILE)
    print(f"Download complete: {TARGET_FILE} ({TARGET_FILE.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    download()

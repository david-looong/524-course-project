"""Download only the TQA JSON files (~60 MB) from the 1.7 GB release zip, using HTTP range requests.

The zip is mostly diagram images, which this project does not use. Python's zipfile can read
a remote zip if we give it a seekable file object that fetches byte ranges on demand.

    python scripts/download_tqa.py            # -> scratch/data/tqa/{train,val,test}/*.json
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tutor_rag import config  # noqa: E402


class RangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url, self.pos = url, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        self.size = int(head.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        data = urllib.request.urlopen(req).read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=config.TQA_DIR)
    ap.add_argument("--url", default=config.TQA_ZIP_URL)
    args = ap.parse_args()

    if all((args.out / rel).exists() for rel in config.TQA_FILES.values()):
        print(f"TQA already present in {args.out}")
        return
    zf = zipfile.ZipFile(io.BufferedReader(RangeFile(args.url), buffer_size=1 << 20))
    for rel in config.TQA_FILES.values():
        member = f"tqa_train_val_test/{rel}"
        dest = args.out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetching {member} ...")
        with zf.open(member) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()

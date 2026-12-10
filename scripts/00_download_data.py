"""
Step 0: fetch the three public datasets into <DATA_ROOT>/raw/ and verify their checksums.

  python scripts/00_download_data.py                 # MOOC + News (automatic), then verify all
  python scripts/00_download_data.py --yoochoose-archive /path/to/yoochoose-data.7z
  python scripts/00_download_data.py --verify-only

Sources and licenses (no raw data is redistributed with this package):
  MOOC       SNAP "MOOC User Action Dataset" (act-mooc), https://snap.stanford.edu/data/act-mooc.html
  News       Misra (2022) News Category Dataset v3, Kaggle rmisra/news-category-dataset, CC BY 4.0
  YooChoose  RecSys Challenge 2015 (YOOCHOOSE GmbH), CC BY-NC-ND 4.0. Obtain the original
             `yoochoose-data.7z` (it contains yoochoose-clicks.dat) from the challenge release or
             a mirror of it, then pass --yoochoose-archive or place yoochoose-clicks.dat yourself.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import urllib.request

import _bootstrap
from lifecycle import config as cf
from lifecycle import io

MOOC_URL = "https://snap.stanford.edu/data/act-mooc.tar.gz"
NEWS_KAGGLE = "rmisra/news-category-dataset"


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fetch_mooc():
    out = io.raw_dir("mooc")
    if (out / "act-mooc" / "mooc_actions.tsv").exists():
        print("MOOC: already present")
        return
    out.mkdir(parents=True, exist_ok=True)
    tgz = out / "act-mooc.tar.gz"
    print(f"MOOC: downloading {MOOC_URL}")
    urllib.request.urlretrieve(MOOC_URL, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(out, filter="data")


def fetch_news():
    out = io.raw_dir("news")
    target = out / "News_Category_Dataset_v3.json"
    if target.exists():
        print("News: already present")
        return
    out.mkdir(parents=True, exist_ok=True)
    try:
        import kagglehub
    except ImportError:
        raise SystemExit("News: `pip install kagglehub`, or download News_Category_Dataset_v3.json "
                         f"from Kaggle ({NEWS_KAGGLE}) into {out}")
    print(f"News: downloading Kaggle {NEWS_KAGGLE} via kagglehub")
    src = next(p for p in __import__("pathlib").Path(kagglehub.dataset_download(NEWS_KAGGLE))
               .rglob("News_Category_Dataset_v3.json"))
    shutil.copy(src, target)


def fetch_yoochoose(archive):
    out = io.raw_dir("yoochoose")
    if (out / "yoochoose-clicks.dat").exists():
        print("YooChoose: already present")
        return
    if archive is None:
        print(f"YooChoose: NOT PRESENT. Place yoochoose-clicks.dat in {out} or re-run with "
              f"--yoochoose-archive <yoochoose-data.7z> (see this script's docstring).")
        return
    out.mkdir(parents=True, exist_ok=True)
    try:
        import py7zr
        with py7zr.SevenZipFile(archive) as z:
            z.extract(out, targets=["yoochoose-clicks.dat"])
    except ImportError:
        subprocess.run(["7z", "e", str(archive), f"-o{out}", "yoochoose-clicks.dat", "-y"], check=True)


def verify():
    expected = json.loads((cf.FROZEN_DIR / "raw_data_md5.json").read_text())["files"]
    ok = True
    for ds, files in expected.items():
        for rel, want in files.items():
            p = io.raw_dir(ds) / rel
            if not p.exists():
                print(f"  MISSING   {ds}/{rel}")
                ok = False
                continue
            got = md5(p)
            status = "OK" if got == want else f"MISMATCH (got {got})"
            ok &= got == want
            print(f"  {status:9s} {ds}/{rel}")
    print("All raw files match the paper's inputs." if ok else
          "Some raw files are missing or differ; results may not match the paper.")
    return ok


if __name__ == "__main__":
    ap = _bootstrap.add_root_args(argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--yoochoose-archive", default=None)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    _bootstrap.apply_roots(args)
    if not args.verify_only:
        fetch_mooc()
        fetch_news()
        fetch_yoochoose(args.yoochoose_archive)
    raise SystemExit(0 if verify() else 1)

"""Fetch FI-2010 from the DeepLOB authors' repository into data/."""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://raw.githubusercontent.com/zcakhaa/"
       "DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/"
       "master/data/data.zip")
TARGET = Path(__file__).resolve().parents[1] / "data"

if __name__ == "__main__":
    TARGET.mkdir(exist_ok=True)
    print("Downloading (about 56 MB)...")
    with urllib.request.urlopen(URL) as response:
        zipfile.ZipFile(io.BytesIO(response.read())).extractall(TARGET)
    print("Done:", *sorted(p.name for p in TARGET.glob("*.txt")), sep="\n  ")

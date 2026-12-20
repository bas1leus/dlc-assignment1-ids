"""Download CIC-IDS2017 (MachineLearningCSV) from the HuggingFace mirror as Parquet.

Source (unofficial mirror, converted from the official CIC MachineLearningCSV):
    https://huggingface.co/datasets/Ariasyah/cic-ids-2017

Official dataset (form required for the original CSVs):
    https://www.unb.ca/cic/datasets/ids-2017.html

Files are saved to data/raw/*.parquet
"""
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/Ariasyah/cic-ids-2017/resolve/main/machine_learning"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv.parquet",
    "Tuesday-WorkingHours.pcap_ISCX.csv.parquet",
    "Wednesday-workingHours.pcap_ISCX.csv.parquet",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv.parquet",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv.parquet",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv.parquet",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv.parquet",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv.parquet",
]


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip (exists): {dest.name}")
        return
    print(f"downloading: {dest.name}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"  saved {dest.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    for name in FILES:
        download(f"{BASE}/{name}", OUT / name)
    print("done")

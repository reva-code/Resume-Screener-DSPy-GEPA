"""
Download the resume dataset from Kaggle.
Requires KAGGLE_USERNAME and KAGGLE_KEY in your environment
or a ~/.kaggle/kaggle.json credentials file.

Run: python download_data.py
"""
from pathlib import Path
import kaggle

Path("data").mkdir(exist_ok=True)
print("Downloading gauravduttakiit/resume-dataset from Kaggle...")
kaggle.api.authenticate()
kaggle.api.dataset_download_files(
    "gauravduttakiit/resume-dataset",
    path="data/",
    unzip=True,
)
print("Done. Files in data/:")
for f in Path("data").iterdir():
    print(f"  {f.name}")

from pathlib import Path
import requests
import zipfile

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

URL = "https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip"

ZIP_PATH = DATA_DIR / "pizza_steak_sushi.zip"

print("Downloading FoodVision dataset...")

response = requests.get(URL, timeout=120)
response.raise_for_status()

ZIP_PATH.write_bytes(response.content)

print("Extracting dataset...")

with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
    zip_ref.extractall(DATA_DIR)

ZIP_PATH.unlink()

print("Dataset downloaded successfully!")
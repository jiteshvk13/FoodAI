import zipfile
from config.paths_config import RAW_DATA_DIR

zip_path = RAW_DATA_DIR / "food-101.zip"

# Extract into a separate folder
extract_dir = RAW_DATA_DIR / "extracted"

extract_dir.mkdir(parents=True, exist_ok=True)

print("Checking ZIP archive...")

if not zipfile.is_zipfile(zip_path):
    raise ValueError("Invalid ZIP archive.")

print("ZIP is valid. Starting extraction...")

with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(extract_dir)

print("Food-101 extraction completed!")

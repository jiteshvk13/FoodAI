from dotenv import load_dotenv
import os
import subprocess
import zipfile

from config.paths_config import RAW_DATA_DIR

# Load environment variables
load_dotenv()

os.environ["KAGGLE_USERNAME"] = os.getenv("KAGGLE_USERNAME")
os.environ["KAGGLE_API_TOKEN"] = os.getenv("KAGGLE_API_TOKEN")

# ZIP file path
zip_path = RAW_DATA_DIR / "food-101.zip"

# Ensure raw data directory exists
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Download dataset if ZIP is missing or empty
if not zip_path.exists() or zip_path.stat().st_size == 0:

    print("Downloading Food-101 dataset...")

    subprocess.run(
        [
            "kaggle",
            "datasets",
            "download",
            "-d",
            "dansbecker/food-101",
            "-p",
            str(RAW_DATA_DIR),
        ],
        check=True,
    )

else:
    print("Dataset already downloaded. Skipping download.")

# Validate ZIP before extraction
if not zipfile.is_zipfile(zip_path):
    raise ValueError("Downloaded file is not a valid ZIP archive.")

print("ZIP validation successful.")

# Extract dataset

with zipfile.ZipFile(zip_path, "r") as zip_ref:

    for info in zip_ref.infolist():

        if info.is_dir():
            (RAW_DATA_DIR / info.filename).mkdir(parents=True, exist_ok=True)
            continue

        output_path = RAW_DATA_DIR / info.filename

        # Skip files that were completely extracted earlier
        if output_path.exists() and output_path.stat().st_size == info.file_size:
            continue

        try:
            zip_ref.extract(info, RAW_DATA_DIR)
            print(f"Extracted: {info.filename}")

        except Exception as e:
            print(f"\nExtraction failed!")
            print(f"File: {info.filename}")
            print(f"Error: {type(e).__name__}: {e}")
            break

print("Extraction process finished.")

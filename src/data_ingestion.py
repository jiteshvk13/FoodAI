import sys
import shutil
from src.logger import get_logger
from src.exception import CustomException
from pathlib import Path
from typing import List
from config.paths_config import (
    RAW_DATA_DIR,
    INTERIM_DATA_DIR,
    IMAGES_DIR,
    TRAIN_FILE,
    TEST_FILE,
)

logger = get_logger(__name__)


class DataIngestion:
    def __init__(self):
        self.selected_classes = [
            "omelette",
            "pizza",
            "waffles",
            "ice_cream",
            "spring_rolls",
            "french_fries",
        ]
        self.images_dir = IMAGES_DIR
        self.train_file = TRAIN_FILE
        self.test_file = TEST_FILE
        self.interim_dir = INTERIM_DATA_DIR

    def read_metadata(self, file_path: Path) -> List[str]:
        try:
            logger.info(f"Reading metadata from: {file_path}")
            with open(file_path, "r") as f:
                metadata = f.readlines()
            logger.info(f"Successfully read {len(metadata)} records")
            return metadata
        except Exception as e:
            logger.error(f"Error while Reading the metadata: {file_path}")
            raise CustomException(e, sys) from e

    def filter_selected_classes(self, metadata: List[str]) -> List[str]:
        try:
            logger.info(f"Started Filtering the Classes")
            filtered_data = []
            for line in metadata:
                class_name = line.strip().split("/")[0]
                if class_name in self.selected_classes:
                    filtered_data.append(line.strip())
            logger.info(f"Filtering Classes Successfully")
            return filtered_data
        except Exception as e:
            logger.error(f"Error while filtering the Data")
            raise CustomException(e, sys) from e

    def get_image_paths(self, filtered_data: List[str]) -> List[Path]:
        try:
            logger.info(f"Started Image Data")
            images_paths = []

            for image in filtered_data:
                class_name, label_id = image.split("/")
                image_path = self.images_dir / class_name / f"{label_id}.jpg"
                images_paths.append(image_path)

            logger.info(f"Successfully generated {len(images_paths)} image paths")
            return images_paths
        except Exception as e:
            logger.error(f"Error while getting  the image Data")
            raise CustomException(e, sys) from e

    def copy_images(self, image_paths: List[Path], destination_dir: Path) -> None:
        try:
            logger.info(f"Started copying images to {destination_dir}")
            for image_path in image_paths:
                class_name = image_path.parent.name
                target_dir = destination_dir / class_name
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, target_dir / image_path.name)
            logger.info(f"Successfully copied {len(image_paths)} images")

        except Exception as e:
            logger.error("Error while copying images")
            raise CustomException(e, sys) from e

    def initiate_data_ingestion(self) -> None:
        try:
            logger.info("Started data Ingestion for train and Test")

            train_metadata = self.read_metadata(self.train_file)
            train_classes = self.filter_selected_classes(train_metadata)
            train_image_paths = self.get_image_paths(train_classes)
            self.copy_images(train_image_paths, self.interim_dir / "train")

            test_metadata = self.read_metadata(self.test_file)
            test_classes = self.filter_selected_classes(test_metadata)
            test_image_paths = self.get_image_paths(test_classes)
            self.copy_images(test_image_paths, self.interim_dir / "test")
            logger.info("Saved train and Test Images to the Interim Dir")
        except Exception as e:
            logger.error("Error while Data Ingestion Process")
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    ingestion = DataIngestion()
    ingestion.initiate_data_ingestion()

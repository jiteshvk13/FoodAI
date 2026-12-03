from src.logger import get_logger
from src.exception import CustomException
import sys
from pathlib import Path
from config.paths_config import INTERIM_DATA_DIR
from PIL import Image

logger = get_logger(__name__)


class DataValidation:
    def __init__(self):
        self.train_dir = INTERIM_DATA_DIR / "train"
        self.test_dir = INTERIM_DATA_DIR / "test"
        self.selected_classes = [
            "omelette",
            "pizza",
            "waffles",
            "ice_cream",
            "spring_rolls",
            "french_fries",
        ]
        self.expected_train_count = 750
        self.expected_test_count = 250

    def validate_class_directories(self) -> None:
        try:
            logger.info("Started validating class directories")

            for directory in [self.train_dir, self.test_dir]:

                if not directory.exists():
                    raise FileNotFoundError(f"Directory does not exist: {directory}")

                for class_name in self.selected_classes:
                    class_dir = directory / class_name

                    if not class_dir.is_dir():
                        raise FileNotFoundError(f"Class directory missing: {class_dir}")

            logger.info("All expected class directories are present")

        except Exception as e:
            logger.error("Error while validating class directories")
            raise CustomException(e, sys) from e

    def validate_image_counts(self, path: Path) -> bool:
        try:
            logger.info(f"Started validating image counts in {path}")
            if path == self.train_dir:
                expected_count = self.expected_train_count
            elif path == self.test_dir:
                expected_count = self.expected_test_count
            else:
                raise ValueError(f"Unexpected directory: {path}")

            for class_name in self.selected_classes:
                class_dir = path / class_name
                actual_count = len(list(class_dir.iterdir()))

                if actual_count != expected_count:
                    raise ValueError(
                        f"Image count mismatch for {class_name}. "
                        f"Expected: {expected_count}, Found: {actual_count}"
                    )

                logger.info(
                    f"{class_name}: {actual_count} images validated successfully"
                )

            logger.info(f"Image count validation successful for {path}")
            return True

        except Exception as e:
            logger.error("Error while validating image counts")
            raise CustomException(e, sys) from e

    def validate_image_paths(self, path: Path) -> bool:
        try:
            logger.info(f"Started validating image paths in {path}")
            total_images = 0
            for class_name in self.selected_classes:
                class_dir = path / class_name

                for image_path in class_dir.iterdir():
                    if not image_path.is_file():
                        raise FileNotFoundError(f"Invalid image path: {image_path}")

                    total_images += 1

            logger.info(f"Successfully validated {total_images} image paths in {path}")
            return True

        except Exception as e:
            logger.error("Error while validating image paths")
            raise CustomException(e, sys) from e

    def validate_image_integrity(self, path: Path) -> bool:
        try:
            logger.info(f"Started validating image integrity in {path}")
            total_images = 0

            for class_name in self.selected_classes:
                class_dir = path / class_name

                for image_path in class_dir.iterdir():

                    if image_path.is_file():
                        try:
                            with Image.open(image_path) as img:
                                img.verify()

                            total_images += 1

                        except Exception as e:
                            raise ValueError(
                                f"Corrupted or invalid image: {image_path}"
                            ) from e

            logger.info(f"Successfully validated {total_images} images in {path}")

            return True

        except Exception as e:
            logger.error("Error while validating image integrity")
            raise CustomException(e, sys) from e

    def initiate_data_validation(self) -> None:
        try:
            logger.info("Started Data Validation")

            self.validate_class_directories()

            self.validate_image_counts(self.train_dir)
            self.validate_image_counts(self.test_dir)

            self.validate_image_paths(self.train_dir)
            self.validate_image_paths(self.test_dir)

            self.validate_image_integrity(self.train_dir)
            self.validate_image_integrity(self.test_dir)

            logger.info("Data Validation completed successfully")

        except Exception as e:
            logger.error("Error during Data Validation")
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    validation = DataValidation()
    validation.initiate_data_validation()

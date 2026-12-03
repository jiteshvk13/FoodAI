from src.logger import get_logger
from src.exception import CustomException
import sys
from pathlib import Path
from config.paths_config import INTERIM_DATA_DIR
from PIL import Image
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

logger = get_logger(__name__)


class DataPreprocessing:
    def __init__(self):
        self.train_dir = INTERIM_DATA_DIR / "train"
        self.test_dir = INTERIM_DATA_DIR / "test"
        self.image_size = (228, 228)
        self.batch_size = 64

    def get_transforms(self):
        try:
            logger.info("Initiated Train and Test Transform")

            train_transform = transforms.Compose(
                [
                    transforms.Resize(self.image_size),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(10),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ]
            )

            test_transform = transforms.Compose(
                [
                    transforms.Resize(self.image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ]
            )

            logger.info("Completed Train and Test Transform")

            return train_transform, test_transform

        except Exception as e:
            logger.error("Error While Transforming Images")
            raise CustomException(e, sys) from e

    def load_dataset(self):
        try:
            logger.info("Initiated Dataset Loading")

            train_transform, test_transform = self.get_transforms()

            train_dataset = datasets.ImageFolder(
                root=self.train_dir, transform=train_transform
            )

            test_dataset = datasets.ImageFolder(
                root=self.test_dir, transform=test_transform
            )

            if train_dataset.class_to_idx != test_dataset.class_to_idx:
                raise ValueError("Train and Test class mappings do not match")

            logger.info("Dataset Loading Completed Successfully")

            return train_dataset, test_dataset

        except Exception as e:
            logger.error("Error While Loading Dataset")
            raise CustomException(e, sys) from e

    def create_dataloaders(self):
        try:
            logger.info("Initiated DataLoaders")

            train_dataset, test_dataset = self.load_dataset()

            train_loader = DataLoader(
                dataset=train_dataset,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=False,
                num_workers=2,
            )

            test_loader = DataLoader(
                dataset=test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=2,
            )

            logger.info("DataLoader Completed Successfully")

            return train_loader, test_loader

        except Exception as e:
            logger.error("Error While Creating Dataloader")
            raise CustomException(e, sys) from e

    def initiate_data_preprocessing(self):
        try:
            logger.info("Initiating Data Preprocessing")

            train_loader, test_loader = self.create_dataloaders()

            logger.info("Data Preprocessing Completed Successfully")

            return train_loader, test_loader

        except Exception as e:
            logger.error("Error During Data Preprocessing")
            raise CustomException(e, sys) from e


if __name__ == "__main__":
    preprocessing = DataPreprocessing()

    train_loader, test_loader = preprocessing.initiate_data_preprocessing()

    images, labels = next(iter(train_loader))

    print("Training images:", images.shape)
    print("Training labels:", labels.shape)

    images, labels = next(iter(test_loader))

    print("Testing images:", images.shape)
    print("Testing labels:", labels.shape)

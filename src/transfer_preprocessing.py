from src.logger import get_logger
from src.exception import CustomException
from config.paths_config import INTERIM_DATA_DIR

import sys
from torchvision import transforms, datasets
from torch.utils.data import DataLoader

logger = get_logger(__name__)


class TransferPreprocessing:

    def __init__(self):
        self.train_dir = INTERIM_DATA_DIR / "train"
        self.test_dir = INTERIM_DATA_DIR / "test"

        self.image_size = (224, 224)
        self.batch_size = 64

        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def get_transforms(self):
        try:
            logger.info("Initializing ResNet50 Transforms")

            train_transform = transforms.Compose(
                [
                    transforms.Resize(self.image_size),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(10),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=self.mean, std=self.std),
                ]
            )

            test_transform = transforms.Compose(
                [
                    transforms.Resize(self.image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=self.mean, std=self.std),
                ]
            )

            return train_transform, test_transform

        except Exception as e:
            logger.error("Error While Creating ResNet50 Transforms")
            raise CustomException(e, sys) from e

    def load_dataset(self):
        try:
            logger.info("Loading ResNet50 Dataset")

            train_transform, test_transform = self.get_transforms()

            train_dataset = datasets.ImageFolder(
                root=self.train_dir, transform=train_transform
            )

            test_dataset = datasets.ImageFolder(
                root=self.test_dir, transform=test_transform
            )

            if train_dataset.class_to_idx != test_dataset.class_to_idx:
                raise ValueError("Train and Test class mappings do not match")

            return train_dataset, test_dataset

        except Exception as e:
            logger.error("Error While Loading ResNet50 Dataset")
            raise CustomException(e, sys) from e

    def create_dataloaders(self):
        try:
            logger.info("Creating ResNet50 DataLoaders")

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

            return train_loader, test_loader

        except Exception as e:
            logger.error("Error While Creating ResNet50 DataLoaders")
            raise CustomException(e, sys) from e

    def initiate_data_preprocessing(self):
        try:
            logger.info("Initiating ResNet50 Preprocessing")

            train_loader, test_loader = self.create_dataloaders()

            logger.info("ResNet50 Preprocessing Completed")

            return train_loader, test_loader

        except Exception as e:
            logger.error("Error During ResNet50 Preprocessing")
            raise CustomException(e, sys) from e


if __name__ == "__main__":

    preprocessing = TransferPreprocessing()

    train_loader, test_loader = preprocessing.initiate_data_preprocessing()

    images, labels = next(iter(train_loader))

    print("Training images:", images.shape)
    print("Training labels:", labels.shape)

    images, labels = next(iter(test_loader))

    print("Testing images:", images.shape)
    print("Testing labels:", labels.shape)

import torch
import torch.nn as nn

from src.logger import get_logger
from src.exception import CustomException
import sys

logger = get_logger(__name__)


class CNNConfig:

    def __init__(self):
        self.input_channels = 3
        self.num_classes = 6

        self.conv_layers = [32, 64, 128, 256]
        self.kernel_size = 3
        self.stride = 1
        self.padding = 1
        self.pool_size = 2

        self.dropout = 0.3


class CustomCNN(nn.Module):

    def __init__(self, config=None):
        super().__init__()

        self.config = config if config is not None else CNNConfig()
        self.num_classes = self.config.num_classes

        self.build_model()

    def build_model(self):
        try:
            logger.info("Initiating CNN V2 Model Architecture")

            self.features = nn.Sequential(
                # Convolutional Block 1
                nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2),
                # Convolutional Block 2
                nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2),
                # Convolutional Block 3
                nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2),
                # Convolutional Block 4
                nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2),
            )

            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Dropout(self.config.dropout),
                nn.Linear(256, self.config.num_classes),
            )

            logger.info("CNN V2 Model Architecture Created Successfully")

        except Exception as e:
            logger.error("Error While Building CNN V2 Model")
            raise CustomException(e, sys) from e

    def forward(self, x):
        try:
            x = self.features(x)
            x = self.classifier(x)

            return x

        except Exception as e:
            logger.error("Error During Forward Propagation")
            raise CustomException(e, sys) from e

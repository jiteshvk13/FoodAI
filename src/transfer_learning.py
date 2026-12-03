import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

from src.logger import get_logger
from src.exception import CustomException
import sys

logger = get_logger(__name__)


class ResNetConfig:
    def __init__(self):
        self.num_classes = 6
        self.freeze_backbone = True


class ResNet50Model(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config if config is not None else ResNetConfig()

        self.build_model()

    def build_model(self):
        try:
            logger.info("Initializing ResNet50 Model")
            self.model = resnet50(weights=ResNet50_Weights.DEFAULT)

            if self.config.freeze_backbone:
                for param in self.model.parameters():
                    param.requires_grad = False
            in_features = self.model.fc.in_features
            self.model.fc = nn.Linear(in_features, self.config.num_classes)
            logger.info("ResNet50 Model Created Successfully")

        except Exception as e:
            logger.error("Error While Building ResNet50 Model")
            raise CustomException(e, sys) from e

    def forward(self, x):
        try:
            return self.model(x)

        except Exception as e:
            logger.error("Error During ResNet50 Forward Propagation")
            raise CustomException(e, sys) from e

    def load_checkpoint(self, checkpoint_path):
        try:
            logger.info("Loading ResNet50 checkpoint")

            state_dict = torch.load(
                checkpoint_path, map_location="cpu", weights_only=True
            )

            self.model.load_state_dict(state_dict)

            logger.info("ResNet50 checkpoint loaded successfully")

        except Exception as e:
            logger.error("Error loading ResNet50 checkpoint")
            raise CustomException(e, sys) from e

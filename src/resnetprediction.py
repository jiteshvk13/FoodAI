import sys
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

from config.paths_config import TRANSFER_MODEL_DIR
from src.transfer_learning import ResNet50Model
from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)


class ResNetPrediction:

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.checkpoint_path = TRANSFER_MODEL_DIR / "resnet50_25_epochs.pth"

        self.class_names = [
            "french_fries",
            "ice_cream",
            "omelette",
            "pizza",
            "spring_rolls",
            "waffles",
        ]

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        self.model = self.load_model()

    def load_model(self):
        try:
            logger.info("Loading ResNet50 model")

            model = ResNet50Model()

            model.load_checkpoint(self.checkpoint_path)

            model.to(self.device)
            model.eval()

            logger.info("ResNet50 model loaded successfully")

            return model

        except Exception as e:
            logger.error("Error while loading ResNet50 model")
            raise CustomException(e, sys) from e

    def predict(self, image_path):
        try:
            logger.info("Starting ResNet50 prediction")

            image = Image.open(image_path).convert("RGB")

            image_tensor = self.transform(image).unsqueeze(0)
            image_tensor = image_tensor.to(self.device)

            with torch.no_grad():
                outputs = self.model(image_tensor)

                probabilities = F.softmax(outputs, dim=1)

                confidence, predicted = torch.max(probabilities, dim=1)

            predicted_class = self.class_names[predicted.item()]
            confidence_score = confidence.item() * 100

            logger.info(f"Prediction completed: {predicted_class}")

            return {
                "predicted_class": predicted_class,
                "confidence": round(confidence_score, 2),
            }

        except Exception as e:
            logger.error("Error during ResNet50 prediction")
            raise CustomException(e, sys) from e

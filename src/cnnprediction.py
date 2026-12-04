import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.logger import get_logger
from src.exception import CustomException
from src.model_architecture import CustomCNN
from config.paths_config import CNN_MODEL_DIR

import sys

logger = get_logger(__name__)


class FoodPrediction:

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model_path = CNN_MODEL_DIR / "experiment_v2_228_best.pth"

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
                transforms.Resize((228, 228)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

        self.model = self.load_model()

    def load_model(self):
        try:
            logger.info("Loading CustomCNN V2 Model")

            model = CustomCNN()

            state_dict = torch.load(
                self.model_path, map_location="cpu", weights_only=True
            )

            model.load_state_dict(state_dict)

            model.to(self.device)
            model.eval()

            logger.info("CustomCNN V2 Model Loaded Successfully")

            return model

        except Exception as e:
            logger.error("Error While Loading CustomCNN V2 Model")
            raise CustomException(e, sys) from e

    def predict(self, image_path):
        try:
            logger.info("Initiating Food Image Prediction")

            with Image.open(image_path) as image:
                image = image.convert("RGB")
                image_tensor = self.transform(image).unsqueeze(0)

            image_tensor = image_tensor.to(self.device)

            with torch.no_grad():
                outputs = self.model(image_tensor)

                probabilities = F.softmax(outputs, dim=1)

                confidence, predicted_idx = torch.max(probabilities, dim=1)

            predicted_class = self.class_names[predicted_idx.item()]
            confidence_score = confidence.item() * 100

            logger.info("Food Image Prediction Completed")

            return {
                "predicted_class": predicted_class,
                "confidence": round(confidence_score, 2),
            }

        except Exception as e:
            logger.error("Error During Food Image Prediction")
            raise CustomException(e, sys) from e

import torch
import torch.nn as nn
import sys
import time

from src.logger import get_logger
from src.exception import CustomException
from src.transfer_learning import ResNet50Model
from src.transfer_preprocessing import TransferPreprocessing
from config.paths_config import TRANSFER_MODEL_DIR

logger = get_logger(__name__)


class TransferTrainingConfig:
    def __init__(self):
        self.epochs = 25
        self.learning_rate = 0.001
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = TRANSFER_MODEL_DIR / "resnet50_retrained_best.pth"


class TransferModelTraining:

    def __init__(self, config=None):
        self.config = config if config is not None else TransferTrainingConfig()

        self.device = self.config.device
        self.criterion = nn.CrossEntropyLoss()

    def train_one_epoch(self, model, train_loader, optimizer):
        try:
            model.train()

            # Keep the frozen ResNet backbone in evaluation mode.
            model.model.eval()
            model.model.fc.train()

            running_loss = 0.0
            correct = 0
            total = 0

            for images, labels in train_loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()

                outputs = model(images)

                loss = self.criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                batch_size = labels.size(0)

                running_loss += loss.item() * batch_size

                predicted = outputs.argmax(dim=1)

                total += batch_size
                correct += (predicted == labels).sum().item()

            epoch_loss = running_loss / total
            epoch_accuracy = 100 * correct / total

            return epoch_loss, epoch_accuracy

        except Exception as e:
            logger.error("Error During ResNet50 Training Epoch")
            raise CustomException(e, sys) from e

    def evaluate_model(self, model, test_loader):
        try:
            model.eval()

            running_loss = 0.0
            correct = 0
            total = 0

            with torch.no_grad():

                for images, labels in test_loader:

                    images = images.to(self.device)
                    labels = labels.to(self.device)

                    outputs = model(images)

                    loss = self.criterion(outputs, labels)

                    batch_size = labels.size(0)

                    running_loss += loss.item() * batch_size

                    predicted = outputs.argmax(dim=1)

                    total += batch_size
                    correct += (predicted == labels).sum().item()

            test_loss = running_loss / total
            test_accuracy = 100 * correct / total

            return test_loss, test_accuracy

        except Exception as e:
            logger.error("Error During ResNet50 Evaluation")
            raise CustomException(e, sys) from e

    def save_model(self, model):
        try:
            TRANSFER_MODEL_DIR.mkdir(parents=True, exist_ok=True)

            torch.save(model.state_dict(), self.config.checkpoint_path)

            logger.info(f"ResNet50 checkpoint saved: {self.config.checkpoint_path}")

        except Exception as e:
            logger.error("Error While Saving ResNet50 Model")
            raise CustomException(e, sys) from e

    def train_model(self, model, train_loader, test_loader):
        try:
            logger.info("Starting ResNet50 Training")

            model = model.to(self.device)

            optimizer = torch.optim.Adam(
                filter(lambda param: param.requires_grad, model.parameters()),
                lr=self.config.learning_rate,
            )

            best_accuracy = 0.0

            for epoch in range(self.config.epochs):

                start_time = time.time()

                train_loss, train_accuracy = self.train_one_epoch(
                    model, train_loader, optimizer
                )

                test_loss, test_accuracy = self.evaluate_model(model, test_loader)

                if test_accuracy > best_accuracy:
                    best_accuracy = test_accuracy
                    self.save_model(model)

                epoch_time = time.time() - start_time

                logger.info(
                    f"Epoch [{epoch + 1}/{self.config.epochs}] "
                    f"Train Loss: {train_loss:.4f} "
                    f"Train Accuracy: {train_accuracy:.2f}% "
                    f"Test Loss: {test_loss:.4f} "
                    f"Test Accuracy: {test_accuracy:.2f}% "
                    f"Time: {epoch_time:.2f}s"
                )

                print(
                    f"Epoch [{epoch + 1}/{self.config.epochs}] "
                    f"Train Loss: {train_loss:.4f} "
                    f"Train Accuracy: {train_accuracy:.2f}% "
                    f"Test Loss: {test_loss:.4f} "
                    f"Test Accuracy: {test_accuracy:.2f}% "
                    f"Time: {epoch_time:.2f}s",
                    flush=True,
                )

            logger.info("ResNet50 Training Completed")
            logger.info(f"Best Test Accuracy: {best_accuracy:.2f}%")

            return model

        except Exception as e:
            logger.error("Error During ResNet50 Training Pipeline")
            raise CustomException(e, sys) from e

    def initiate_transfer_training(self):
        try:
            logger.info("Initiating ResNet50 Training Pipeline")

            preprocessing = TransferPreprocessing()

            train_loader, test_loader = preprocessing.initiate_data_preprocessing()

            model = ResNet50Model()

            trained_model = self.train_model(model, train_loader, test_loader)

            logger.info("ResNet50 Training Pipeline Completed")

            return trained_model

        except Exception as e:
            logger.error("Error Initiating ResNet50 Training Pipeline")
            raise CustomException(e, sys) from e


if __name__ == "__main__":

    training = TransferModelTraining()

    training.initiate_transfer_training()

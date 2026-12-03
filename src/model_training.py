import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src.logger import get_logger
from src.exception import CustomException
from src.model_architecture import CustomCNN
from src.data_processing import DataPreprocessing

from config.paths_config import CNN_MODEL_DIR, METRICS_DIR, PLOTS_DIR

torch.set_num_threads(8)

logger = get_logger(__name__)


class TrainingConfig:

    def __init__(self):
        self.epochs = 25
        self.learning_rate = 0.01
        self.weight_decay = 0.001
        self.experiment_name = "Food_CNN_Experiment"
        self.run_name = "CNN_25_Epochs_lr"


class ModelTraining:

    def __init__(self, config=None):
        self.config = config if config is not None else TrainingConfig()

    def setup_mlflow(self):
        try:
            logger.info("Setting Up MLflow Experiment")
            mlflow.set_experiment(self.config.experiment_name)
            logger.info(f"MLflow Experiment: {self.config.experiment_name}")
        except Exception as e:
            logger.error("Error While Setting Up MLflow")
            raise CustomException(e, sys) from e

    def initialize_model(self):
        try:
            logger.info("Initializing CNN Model")

            self.model = CustomCNN()
            self.criterion = nn.CrossEntropyLoss()

            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )

            logger.info("Model, Loss Function and Optimizer Initialized Successfully")

        except Exception as e:
            logger.error("Error While Initializing Model Components")
            raise CustomException(e, sys) from e

    def log_parameters(self):
        try:
            logger.info("Logging Training Parameters to MLflow")

            mlflow.log_params(
                {
                    "epochs": self.config.epochs,
                    "learning_rate": self.config.learning_rate,
                    "weight_decay": self.config.weight_decay,
                    "optimizer": "Adam",
                    "loss_function": "CrossEntropyLoss",
                    "batch_size": 64,
                    "image_size": "128x128",
                    "num_classes": 6,
                    "architecture": "CustomCNN",
                }
            )

            logger.info("Training Parameters Logged Successfully")

        except Exception as e:
            logger.error("Error While Logging Training Parameters")
            raise CustomException(e, sys) from e

    def train_one_epoch(self, train_loader):
        try:
            self.model.train()

            running_loss = 0.0
            correct_predictions = 0
            total_samples = 0

            for images, labels in train_loader:

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item() * images.size(0)

                _, predicted = torch.max(outputs, 1)

                total_samples += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()

            epoch_loss = running_loss / total_samples
            epoch_accuracy = correct_predictions / total_samples

            return epoch_loss, epoch_accuracy

        except Exception as e:
            logger.error("Error During Training Epoch")
            raise CustomException(e, sys) from e

    def train_model(self, train_loader):
        try:
            logger.info("Starting CNN Model Training")

            history = {"train_loss": [], "train_accuracy": []}

            for epoch in range(self.config.epochs):

                train_loss, train_accuracy = self.train_one_epoch(train_loader)

                history["train_loss"].append(train_loss)
                history["train_accuracy"].append(train_accuracy)

                logger.info(
                    f"Epoch [{epoch + 1}/{self.config.epochs}] "
                    f"Train Loss: {train_loss:.4f} "
                    f"Train Accuracy: {train_accuracy:.4f}"
                )

            logger.info("CNN Model Training Completed Successfully")

            return history

        except Exception as e:
            logger.error("Error During CNN Model Training")
            raise CustomException(e, sys) from e

    def plot_training_history(self, history):
        try:
            logger.info("Generating Training Graphs")

            PLOTS_DIR.mkdir(parents=True, exist_ok=True)

            epochs = range(1, len(history["train_loss"]) + 1)

            plt.figure(figsize=(8, 5))
            plt.plot(epochs, history["train_loss"], label="Training Loss")
            plt.xlabel("Epochs")
            plt.ylabel("Loss")
            plt.title("Training Loss")
            plt.legend()
            plt.grid(True)

            loss_path = PLOTS_DIR / "training_loss.png"
            plt.savefig(loss_path)
            plt.close()

            plt.figure(figsize=(8, 5))
            plt.plot(epochs, history["train_accuracy"], label="Training Accuracy")
            plt.xlabel("Epochs")
            plt.ylabel("Accuracy")
            plt.title("Training Accuracy")
            plt.legend()
            plt.grid(True)

            accuracy_path = PLOTS_DIR / "training_accuracy.png"
            plt.savefig(accuracy_path)
            plt.close()

            mlflow.log_artifact(str(loss_path), artifact_path="plots")
            mlflow.log_artifact(str(accuracy_path), artifact_path="plots")

            logger.info("Training Graphs Generated and Logged Successfully")

        except Exception as e:
            logger.error("Error While Generating Training Graphs")
            raise CustomException(e, sys) from e

    def save_model(self):
        try:
            logger.info("Saving Trained CNN Model")

            CNN_MODEL_DIR.mkdir(parents=True, exist_ok=True)

            model_path = CNN_MODEL_DIR / "food_cnn.pth"

            torch.save(self.model.state_dict(), model_path)

            mlflow.log_artifact(str(model_path), artifact_path="trained_model")

            logger.info(f"CNN Model Saved Successfully: {model_path}")

            return model_path

        except Exception as e:
            logger.error("Error While Saving CNN Model")
            raise CustomException(e, sys) from e

    def evaluate_model(self, test_loader):
        try:
            logger.info("Starting Model Evaluation")

            self.model.eval()

            running_loss = 0.0
            total_samples = 0

            all_labels = []
            all_predictions = []

            with torch.no_grad():

                for images, labels in test_loader:

                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)

                    running_loss += loss.item() * images.size(0)

                    _, predicted = torch.max(outputs, 1)

                    total_samples += labels.size(0)

                    all_labels.extend(labels.cpu().numpy())
                    all_predictions.extend(predicted.cpu().numpy())

            test_loss = running_loss / total_samples

            test_accuracy = (
                sum(
                    true == predicted
                    for true, predicted in zip(all_labels, all_predictions)
                )
                / total_samples
            )

            test_precision = precision_score(
                all_labels, all_predictions, average="macro", zero_division=0
            )

            test_recall = recall_score(
                all_labels, all_predictions, average="macro", zero_division=0
            )

            test_f1 = f1_score(
                all_labels, all_predictions, average="macro", zero_division=0
            )

            test_metrics = {
                "test_loss": test_loss,
                "test_accuracy": test_accuracy,
                "test_precision": test_precision,
                "test_recall": test_recall,
                "test_f1_score": test_f1,
            }

            logger.info(f"Test Loss: {test_loss:.4f}")
            logger.info(f"Test Accuracy: {test_accuracy:.4f}")
            logger.info(f"Test Precision: {test_precision:.4f}")
            logger.info(f"Test Recall: {test_recall:.4f}")
            logger.info(f"Test F1 Score: {test_f1:.4f}")

            logger.info("Model Evaluation Completed Successfully")

            return test_metrics, all_labels, all_predictions

        except Exception as e:
            logger.error("Error During Model Evaluation")
            raise CustomException(e, sys) from e

    def log_test_metrics(self, test_metrics):
        try:
            logger.info("Logging Test Metrics to MLflow")

            mlflow.log_metrics(test_metrics)

            logger.info("Test Metrics Logged Successfully")

        except Exception as e:
            logger.error("Error While Logging Test Metrics")
            raise CustomException(e, sys) from e

    def generate_evaluation_artifacts(self, test_loader, all_labels, all_predictions):
        try:
            logger.info("Generating Evaluation Artifacts")

            METRICS_DIR.mkdir(parents=True, exist_ok=True)
            PLOTS_DIR.mkdir(parents=True, exist_ok=True)

            class_names = test_loader.dataset.classes

            report = classification_report(
                all_labels, all_predictions, target_names=class_names, zero_division=0
            )

            report_path = METRICS_DIR / "classification_report.txt"

            with open(report_path, "w") as file:
                file.write(report)

            confusion_mat = confusion_matrix(all_labels, all_predictions)

            display = ConfusionMatrixDisplay(
                confusion_matrix=confusion_mat, display_labels=class_names
            )

            fig, ax = plt.subplots(figsize=(10, 8))

            display.plot(ax=ax, xticks_rotation=45, colorbar=False)

            plt.title("Test Confusion Matrix")
            plt.tight_layout()

            confusion_path = PLOTS_DIR / "confusion_matrix.png"

            plt.savefig(confusion_path)
            plt.close()

            mlflow.log_artifact(str(report_path), artifact_path="evaluation")

            mlflow.log_artifact(str(confusion_path), artifact_path="plots")

            logger.info("Evaluation Artifacts Generated and Logged Successfully")

        except Exception as e:
            logger.error("Error While Generating Evaluation Artifacts")
            raise CustomException(e, sys) from e

    def initiate_model_training(self):
        try:
            logger.info("Initiating Model Training Pipeline")

            self.setup_mlflow()

            with mlflow.start_run(run_name=self.config.run_name):

                preprocessing = DataPreprocessing()

                train_loader, test_loader = preprocessing.initiate_data_preprocessing()

                self.initialize_model()

                self.log_parameters()

                history = self.train_model(train_loader)

                self.plot_training_history(history)

                model_path = self.save_model()

                test_metrics, all_labels, all_predictions = self.evaluate_model(
                    test_loader
                )

                self.log_test_metrics(test_metrics)

                self.generate_evaluation_artifacts(
                    test_loader, all_labels, all_predictions
                )

                logger.info(
                    "Model Training and Evaluation Pipeline " "Completed Successfully"
                )

                return self.model, history, test_metrics, model_path

        except Exception as e:
            logger.error("Error During Model Training Pipeline")
            raise CustomException(e, sys) from e


if __name__ == "__main__":

    training = ModelTraining()

    model, history, test_metrics, model_path = training.initiate_model_training()

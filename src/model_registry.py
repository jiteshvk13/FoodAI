from src.cnnprediction import FoodPrediction
from src.resnetprediction import ResNetPrediction


class ModelRegistry:
    def __init__(self):
        self.cnn = None
        self.resnet = None

    def get_model(self, model_type="resnet50"):
        if model_type == "resnet50":
            if self.resnet is None:
                self.resnet = ResNetPrediction()
            return self.resnet
        elif model_type == "cnn":
            if self.cnn is None:
                self.cnn = FoodPrediction()
            return self.cnn
        return self.resnet

    def predict(self, image_path, model_type="resnet50"):
        model = self.get_model(model_type)
        result = model.predict(image_path)
        return result


if __name__ == "__main__":
    model = ModelRegistry()
    image_path = "test_images/icecream.jpg"
    resnet_output = model.predict(image_path, model_type="resnet50")
    cnn_output = model.predict(image_path, model_type="cnn")
    print(f"CNN Prediction: {cnn_output} | Resnet Prediction: {resnet_output}")

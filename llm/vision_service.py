import base64
import mimetypes
from pathlib import Path

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage

from pydantic import BaseModel, Field

from config.llm_config import LLMConfig
from src.logger import get_logger

logger = get_logger(__name__)


class ImageValidation(BaseModel):

    is_supported: bool = Field(
        description="Whether the image belongs to one of the six supported food categories"
    )

    detected_category: str = Field(
        description="Detected food category, or unknown if unsupported"
    )

    reason: str = Field(description="Brief explanation of the classification")


class VisionService:

    def __init__(self):
        if not LLMConfig.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY is missing.")

        self.llm = ChatGroq(
            model=LLMConfig.GROQ_MODEL,
            api_key=LLMConfig.GROQ_API_KEY,
            temperature=LLMConfig.TEMPERATURE,
            max_tokens=LLMConfig.MAX_TOKENS,
        )

    def encode_image(self, image_path: str) -> str:
        """
        Convert an image into a Base64 data URL
        so it can be sent to the vision model.
        """

        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        mime_type, _ = mimetypes.guess_type(image_path)

        if mime_type not in ("image/jpeg", "image/png", "image/webp"):
            raise ValueError("Unsupported image format.")

        with open(image_path, "rb") as image_file:
            image_bytes = image_file.read()

        base64_image = base64.b64encode(image_bytes).decode("utf-8")

        return f"data:{mime_type};base64,{base64_image}"

    def validate_food_image(self, image_path: str) -> ImageValidation:
        try:
            image_data_url = self.encode_image(image_path)

            structured_llm = self.llm.with_structured_output(ImageValidation)

            message = HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": """
                        Examine the uploaded image carefully.

                        This application supports ONLY these six food categories:

                        1. Omelette
                        2. Pizza
                        3. Waffles
                        4. Ice cream
                        5. Spring rolls
                        6. French fries

                        Rules:

                        - Return is_supported=True only if the image
                        clearly contains one of these six categories.
                        - Return is_supported=False for other food
                        categories such as burgers, biryani, pasta, etc.
                        - Return is_supported=False for non-food images.
                        - If the image is blurry, ambiguous, or unclear,
                        return is_supported=False.
                        - Do not force an image into one of the six categories.

                        For supported images, return the matching category
                        in detected_category.

                        For unsupported images, return "unknown".

                        Explain your decision briefly.
                        """,
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": image_data_url},
                    },
                ]
            )

            result = structured_llm.invoke([message])

            return result

        except Exception:
            logger.exception("Error validating supported food image")
            raise

    def analyze_food_image(
        self,
        image_path: str,
        predicted_category: str,
    ) -> str:
        """
        Analyze the food image and identify its
        likely variant using the Groq vision model.
        """

        try:
            image_data_url = self.encode_image(image_path)

            prompt = f"""
            A food classification model has predicted
            this broad food category: {predicted_category}.

            Examine the provided image and identify the
            most likely specific food variant.

            For example:
            - Pizza -> Corn pizza, cheese pizza, etc.
            - Omelette -> Cheese omelette, vegetable omelette, etc.

            Instructions:
            1. Use the image as the primary evidence.
            2. Use the predicted category as supporting context.
            3. Do not assume the exact ingredients if they
               are not visually identifiable.
            4. If the variant is unclear, say so.
            5. Do not provide a recipe or nutritional values.

            Return:
            - Predicted category
            - Likely food variant
            - Brief visual explanation
            - Confidence description (high, medium, or low)
            """

            message = HumanMessage(
                content=[
                    {
                        "type": "text",
                        "text": prompt,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": image_data_url,
                        },
                    },
                ]
            )

            response = self.llm.invoke([message])

            return response.content

        except Exception:
            raise


if __name__ == "__main__":
    from src.model_registry import ModelRegistry

    image_path = "test_images/pizza.jpg"
    model_type = "resnet50"  # or "cnn"

    # Step 1: Get prediction from CNN or ResNet50
    model_registry = ModelRegistry()

    prediction = model_registry.predict(
        image_path=image_path,
        model_type=model_type,
    )

    print("Model prediction:", prediction)

    # Step 2: Send actual prediction to Groq Vision
    vision_service = VisionService()

    result = vision_service.analyze_food_image(
        image_path=image_path,
        predicted_category=prediction,
    )

    print("\nGroq Vision Result:")
    print(result)

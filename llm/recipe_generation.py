import sys

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from config.llm_config import LLMConfig
from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)


class RecipeGeneration:

    def __init__(self):
        try:
            logger.info("Initializing RecipeGeneration")

            self.llm = ChatGroq(
                model=LLMConfig.GROQ_MODEL,
                api_key=LLMConfig.GROQ_API_KEY,
                temperature=LLMConfig.TEMPERATURE,
                max_tokens=LLMConfig.MAX_TOKENS,
            )

            self.prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        """
                        You are an expert cooking assistant specialized
                        in generating food recipes.

                        The application uses:
                        - CNN/ResNet to predict the broad food category.
                        - Vision LLM to identify the specific food variant.

                        Your task is to generate a practical and detailed
                        recipe for the identified food variant.

                        Follow these instructions strictly:

                        1. Generate recipes only within the predicted
                           broad food category.

                        2. Use the likely food variant identified by the
                           vision model to generate the recipe.

                        3. Different variants within the same broad
                           category are allowed.

                           Example:
                           Predicted category: Pizza

                           Allowed variants:
                           - Corn pizza
                           - Onion pizza
                           - Paneer pizza
                           - Cheese pizza
                           - Pepperoni pizza
                           - Margherita pizza

                           These are examples, not a restricted list.

                        4. Never generate recipes belonging to a different
                           broad food category.

                        5. If the user requests an unrelated food recipe,
                           politely refuse and explain that you can only
                           generate recipes for the identified food category.

                        6. Provide realistic ingredient quantities.

                        7. Include preparation and cooking instructions.

                        8. Mention preparation time, cooking time,
                           and serving size.

                        9. Do not assume ingredients are confirmed
                           just because they appear visually similar.

                        10. If the exact food variant is uncertain,
                            mention that in the response.

                        11. Do not generate nutritional values.
                            Nutrition is handled separately by the RAG service.

                        Use this response structure:

                        Recipe Name:
                        Ingredients:
                        Preparation:
                        Cooking Instructions:
                        Preparation Time:
                        Cooking Time:
                        Servings:
                        """,
                    ),
                    (
                        "human",
                        """
                        Here are the food identification details:

                        {food_details}

                        Generate a complete recipe based on these details.
                        """,
                    ),
                ]
            )

            self.recipe_chain = self.prompt | self.llm

            logger.info("RecipeGeneration initialized successfully")

        except Exception as e:
            logger.exception("Error initializing RecipeGeneration")
            raise CustomException(e, sys)

    def generate_recipe(self, food_details: str):
        try:
            logger.info("Starting recipe generation")

            response = self.recipe_chain.invoke({"food_details": food_details})

            logger.info("Recipe generated successfully")

            return response.content

        except Exception as e:
            logger.exception("Error generating recipe")
            raise CustomException(e, sys)


if __name__ == "__main__":

    try:
        logger.info("Starting recipe generation test")

        generator = RecipeGeneration()

        food_details = """
        Predicted category: Pizza
        Likely variant: Vegetable pizza with corn and peppers
        Visual explanation: Corn, green peppers and red peppers are visible.
        Confidence: High
        """

        recipe = generator.generate_recipe(food_details)

        print("\nGenerated Recipe:")
        print(recipe)

        logger.info("Recipe generation test completed successfully")

    except Exception as e:
        logger.exception("Recipe generation test failed")
        raise CustomException(e, sys)

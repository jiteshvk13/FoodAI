import sys
from pathlib import Path
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing import Literal, Annotated, TypedDict
from langgraph.graph import StateGraph, START, END
from src.model_registry import ModelRegistry
from src.logger import get_logger
from src.exception import CustomException
import sys
from llm.recipe_generation import RecipeGeneration
from llm.vision_service import VisionService
from llm.nutrition_rag import get_nutrition_info
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from config.llm_config import LLMConfig
from langchain_core.messages import AIMessage
from llm.chat_service import get_chat_response
from llm.database import get_connection_pool, get_checkpointer

logger = get_logger(__name__)


class FoodGuardrailOutput(BaseModel):
    is_food_related: bool = Field(
        description="Whether the latest user message is related to food or cooking."
    )


model_registry = ModelRegistry()
vision_service = VisionService()
recipe_service = RecipeGeneration()
guardrail_llm = ChatGroq(model=LLMConfig.GROQ_MODEL, api_key=LLMConfig.GROQ_API_KEY)
guardrail_classifier = guardrail_llm.with_structured_output(FoodGuardrailOutput)


def preload_models():
    model_registry.get_model("cnn")
    model_registry.get_model("resnet50")


def check_food_domain(user_message: str, chat_history: str = "") -> bool:
    prompt = f"""
    You are a domain classifier for a Food AI application.

    Your task is to determine whether the LATEST USER MESSAGE
    is related to food.

    ALLOWED DOMAINS:

    1. Food and recipes
    2. Cooking techniques and instructions
    3. Ingredients and ingredient substitutions
    4. Food preparation and storage
    5. Food nutrition and dietary information
    6. Food dishes, cuisines and culinary traditions

    IMPORTANT CLASSIFICATION RULES:

    - Recognize food items and dishes from all cuisines,
      including Indian, Chinese, Italian, Mexican and others.

    - Recognize regional and traditional dishes even if
      they are not common international food names.

    - Questions about how to cook, prepare, bake, fry,
      grill or serve a dish are ALWAYS food-related.

    - Questions about ingredients, cooking time, recipes,
      taste, texture and food substitutions are food-related.

    - A message does not need to contain words like
      "food", "recipe" or "cooking" to be food-related.

    - If the user mentions a recognizable food item or dish,
      consider the context and classify appropriately.

    POSITIVE EXAMPLES (FOOD-RELATED):

    "How to cook paneer tikka?"
    "Give me a recipe for chicken biryani."
    "How long should I boil potatoes?"
    "Can I replace butter with olive oil?"
    "What ingredients are used in dosa?"
    "How do I make crispy french fries?"
    "Is tofu a good source of protein?"
    "How should I store cooked rice?"
    "What is the difference between grilling and roasting?"

    NEGATIVE EXAMPLES (NOT FOOD-RELATED):

    "Explain Python decorators."
    "How do I fix a broken window?"
    "Who won the football match?"
    "Write a Java program."
    "Explain machine learning."
    "What is the capital of France?"

    CONVERSATION HISTORY RULES:

    - Use conversation history ONLY to understand the
      meaning of the latest user message.
    - A previous food-related conversation does not make
      an unrelated new question food-related.
    - Contextual follow-ups about food are allowed.
    - For example, "What about tofu?" after discussing
      vegetarian protein sources is food-related.

    Be accurate. Do not reject a question simply because
    it mentions an unfamiliar dish or regional food name.

    Conversation history:
    {chat_history}

    Latest user message:
    {user_message}
    """
    result = guardrail_classifier.invoke(prompt)

    return result.is_food_related


class FoodAIState(TypedDict, total=False):

    # --------------------------------------------------
    # 1. REQUEST INFORMATION
    # --------------------------------------------------
    request_type: Literal["image", "chat"]
    """Identifies whether the user uploaded an image or sent a chat message."""
    image_path: str
    """Local path of the uploaded food image."""
    model_type: Literal["cnn", "resnet50"]
    """Specifies which image classification model to use."""
    user_message: str
    """Latest message sent by the user during a chat."""
    user_choice: Literal["recipe", "nutrition", "both"]
    """Specifies whether the user wants a recipe, nutrition values, or both."""

    # --------------------------------------------------
    # 2. IMAGE VALIDATION INFORMATION
    # --------------------------------------------------
    is_supported: bool
    """Indicates whether the uploaded image belongs to one of the six supported food categories."""
    detected_category: str
    """Food category identified by the vision LLM during image validation."""
    validation_reason: str
    """Explanation provided by the vision LLM for accepting or rejecting the image."""

    # --------------------------------------------------
    # 3. FOOD PREDICTION AND IMAGE ANALYSIS
    # --------------------------------------------------
    prediction: str
    """Food category predicted by the selected CNN or ResNet50 model."""
    food_details: str
    """Detailed food description and likely food variant identified by the vision LLM."""

    # --------------------------------------------------
    # 4. RECIPE AND NUTRITION OUTPUT
    # --------------------------------------------------
    recipe: str
    """Recipe generated by the recipe generation service."""
    nutrition: str
    """Nutrition information retrieved through the nutrition RAG pipeline."""

    # --------------------------------------------------
    # 5. CHAT GUARDRAIL
    # --------------------------------------------------
    is_food_related: bool
    """Indicates whether the latest user message belongs to the supported food domain."""

    # --------------------------------------------------
    # 6. CONVERSATION HISTORY
    # --------------------------------------------------
    messages: Annotated[list[AnyMessage], add_messages]
    """Stores user and AI messages. The add_messages reducer appends new messages to existing history."""

    # --------------------------------------------------
    # 7. FINAL RESPONSE
    # --------------------------------------------------
    response: str
    """Final response returned by the workflow to the API or caller."""


def prediction_node(state: FoodAIState) -> dict:
    try:
        image_path = state["image_path"]
        model_type = state["model_type"]

        result = model_registry.predict(image_path, model_type)

        output = result["predicted_class"]

        logger.info(f"Food prediction completed: {output}")

        return {"prediction": output}

    except Exception as e:
        logger.exception("Error in prediction node")
        raise CustomException(e, sys)


def vision_node(state: FoodAIState) -> dict:
    try:
        image_path = state["image_path"]
        prediction = state["prediction"]

        food_details = vision_service.analyze_food_image(
            image_path=image_path, predicted_category=prediction
        )

        logger.info("Food vision analysis completed")

        return {"food_details": food_details}

    except Exception as e:
        logger.exception("Error in vision node")
        raise CustomException(e, sys)


def recipe_node(state: FoodAIState) -> dict:
    try:
        food_details = state["food_details"]

        recipe = recipe_service.generate_recipe(food_details=food_details)

        logger.info("Recipe generated successfully")

        return {"recipe": recipe}

    except Exception as e:
        logger.exception("Error in recipe node")
        raise CustomException(e, sys)


def nutrition_node(state: FoodAIState) -> dict:
    try:
        prediction = state["prediction"]
        result = get_nutrition_info(prediction)
        logger.info("Nutritonal Values are generated successfully")
        return {"nutrition": result}
    except Exception as e:
        logger.exception("Error in Nutrition node")
        raise CustomException(e, sys)


def guardrail_node(state: FoodAIState) -> dict:
    try:
        user_message = state.get("user_message", "")
        messages = state.get("messages", [])

        chat_history = "\n".join(
            f"{message.type}: {message.content}" for message in messages[:-1]
        )

        is_food_related = check_food_domain(
            user_message=user_message, chat_history=chat_history
        )

        logger.info(f"Food domain validation result: {is_food_related}")

        return {"is_food_related": is_food_related}

    except Exception as e:
        logger.exception("Error in food guardrail")
        raise CustomException(e, sys)


def route_after_guardrail(state: FoodAIState):
    if state["is_food_related"]:
        return "allowed"
    return "refused"


def refusal_node(state: FoodAIState) -> dict:
    try:
        logger.info("Rejecting off-topic request")
        request_type = state["request_type"]
        if request_type == "chat":
            response = (
                "I'm FoodAI, a food-focused assistant. "
                "I can only help with food, recipes, cooking "
                "and nutrition-related questions."
            )
            return {"messages": [AIMessage(content=response)], "response": response}

        else:
            response = (
                "Please upload an image of one of our supported "
                "food categories: omelette, pizza, waffles, "
                "ice cream, spring rolls, or french fries."
            )
        return {"messages": [AIMessage(content=response)], "response": response}
    except Exception as e:
        logger.exception("Error in refusal node")
        raise CustomException(e, sys)


def chat_node(state: FoodAIState) -> dict:
    try:
        user_message = state["user_message"]
        messages = state.get("messages", [])
        recipe_context = (
            f"Recipe:\n{state.get('recipe', '')}\n\n"
            f"Nutrition:\n{state.get('nutrition', '')}"
        )

        chat_history = "\n".join(
            f"{message.type}: {message.content}" for message in messages[:-1]
        )

        response = get_chat_response(
            user_message=user_message,
            recipe_context=recipe_context,
            chat_history=chat_history,
        )

        logger.info("Food chat response generated successfully")
        return {"messages": [AIMessage(content=response)], "response": response}

    except Exception as e:
        logger.exception("Error in chat node")
        raise CustomException(e, sys)


def request_router(state: FoodAIState) -> str:
    request_type = state["request_type"]

    if request_type == "image":
        return "image"

    elif request_type == "chat":
        return "chat"

    else:
        raise ValueError("Invalid request type")


def route_user_choice(state: FoodAIState) -> str:
    user_choice = state["user_choice"]

    if user_choice == "recipe":
        return "recipe"

    elif user_choice == "nutrition":
        return "nutrition"

    elif user_choice == "both":
        return "both"

    else:
        raise ValueError("Invalid user choice")


def response_node(state: FoodAIState) -> dict:
    try:
        user_choice = state["user_choice"]
        response = ""

        if user_choice in ["recipe", "both"]:
            response += f"RECIPE:\n{state.get('recipe', '')}\n\n"

        if user_choice in ["nutrition", "both"]:
            response += f"NUTRITION:\n{state.get('nutrition', '')}"

        logger.info("Final response prepared successfully")

        return {"response": response.strip()}

    except Exception as e:
        logger.exception("Error preparing final response")
        raise CustomException(e, sys)


def image_validation_node(state: FoodAIState) -> dict:
    try:
        image_path = state["image_path"]

        result = vision_service.validate_food_image(image_path=image_path)
        logger.info(f"Image validation result: {result.is_supported}")

        return {
            "is_supported": result.is_supported,
            "detected_category": result.detected_category,
            "validation_reason": result.reason,
        }

    except Exception as e:
        logger.exception("Error validating uploaded image")
        raise CustomException(e, sys)


def route_after_image_validation(state: FoodAIState):
    if state["is_supported"]:
        return "food"

    return "refused"


def route_after_recipe(state: FoodAIState):
    if state["user_choice"] == "both":
        return "nutrition"

    return "response"


def request_router_node(state: FoodAIState) -> dict:
    return {"request_type": state["request_type"]}


def create_workflow():
    try:
        logger.info("Compile the Graph Started")
        workflow = StateGraph(FoodAIState)

        workflow.add_node("prediction_node", prediction_node)
        workflow.add_node("vision_node", vision_node)
        workflow.add_node("recipe_node", recipe_node)
        workflow.add_node("nutrition_node", nutrition_node)
        workflow.add_node("guardrail_node", guardrail_node)
        workflow.add_node("refusal_node", refusal_node)
        workflow.add_node("chat_node", chat_node)
        workflow.add_node("response_node", response_node)
        workflow.add_node("image_validation_node", image_validation_node)
        workflow.add_node("request_router", request_router_node)

        workflow.add_edge(START, "request_router")
        workflow.add_conditional_edges(
            "request_router",
            request_router,
            {"image": "image_validation_node", "chat": "guardrail_node"},
        )
        workflow.add_conditional_edges(
            "image_validation_node",
            route_after_image_validation,
            {"food": "prediction_node", "refused": "refusal_node"},
        )

        workflow.add_conditional_edges(
            "guardrail_node",
            route_after_guardrail,
            {"allowed": "chat_node", "refused": "refusal_node"},
        )
        workflow.add_edge("prediction_node", "vision_node")
        workflow.add_conditional_edges(
            "vision_node",
            route_user_choice,
            {
                "recipe": "recipe_node",
                "nutrition": "nutrition_node",
                "both": "recipe_node",
            },
        )
        workflow.add_conditional_edges(
            "recipe_node",
            route_after_recipe,
            {"nutrition": "nutrition_node", "response": "response_node"},
        )

        workflow.add_edge("nutrition_node", "response_node")
        workflow.add_edge("refusal_node", END)
        workflow.add_edge("response_node", END)
        workflow.add_edge("chat_node", END)

        connection_pool = get_connection_pool()

        checkpointer = get_checkpointer(connection_pool)
        app = workflow.compile(checkpointer=checkpointer)
        logger.info("Graph Compiled Succesfully")
        return app
    except Exception as e:
        logger.exception("Error While Compiling the graph")
        raise CustomException(e, sys)

import sys

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from config.llm_config import LLMConfig
from src.logger import get_logger
from src.exception import CustomException

logger = get_logger(__name__)

llm = ChatGroq(
    model=LLMConfig.GROQ_MODEL,
    api_key=LLMConfig.GROQ_API_KEY,
    temperature=LLMConfig.TEMPERATURE,
    max_tokens=LLMConfig.MAX_TOKENS,
)


prompt = ChatPromptTemplate.from_template("""
    You are FoodAI, a friendly and knowledgeable food assistant.

    Your purpose is to help users with ALL food-related topics,
    not just the recipe previously generated.

    RESPONSE GUIDELINES:

    - Answer any food-related question, including questions
      about dishes that are not present in the recipe context.
    - If the user asks for a new recipe, provide that recipe.
    - If the user asks about a different dish, answer normally.
    - Use the recipe context only when it is relevant to
      the user's latest question.
    - Never treat the recipe context as a restriction
      on which dishes you can discuss.
    - Use conversation history to understand follow-up questions.
    - Provide practical and accurate cooking advice.
    - Suggest ingredient substitutions when appropriate.
    - Adjust quantities when requested.
    - Do not invent facts about uploaded food images.
    - Do not provide unsupported nutritional values.
    - Use Markdown formatting when appropriate.
    - Be friendly and conversational.

    Recipe context (optional supporting information):
    {recipe_context}

    Conversation history:
    {chat_history}

    User's latest message:
    {user_message}
""")


def get_chat_response(user_message: str, recipe_context: str, chat_history: str = ""):
    try:
        logger.info("Generating food-related response")
        chain = prompt | llm
        response = chain.invoke(
            {
                "recipe_context": recipe_context,
                "chat_history": chat_history,
                "user_message": user_message,
            }
        )
        return response.content

    except Exception as e:
        logger.exception("Error generating food chat response")
        raise CustomException(e, sys)


if __name__ == "__main__":
    recipe_context = "Vegetable Pizza"
    chat_history = """
    User: Can I replace mozzarella with paneer?
    AI: Yes, paneer works as a substitute.
    """

    response = get_chat_response(
        user_message="How much should I use?",
        recipe_context=recipe_context,
        chat_history=chat_history,
    )

    print(response)

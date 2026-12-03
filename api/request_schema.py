from pydantic import BaseModel, Field
from typing import Literal


class ImageRequest(BaseModel):
    model_type: Literal["cnn", "resnet50"] = Field(
        default="resnet50", description="Select the Image Classification Model"
    )
    user_choice: Literal["recipe", "nutrition", "both"] = Field(
        default="both", description="Select the Desired Output"
    )
    user_id: str = Field(
        ..., min_length=1, description="Unique identifier for the user conversation"
    )


class ChatRequest(BaseModel):

    user_id: str = Field(
        ..., min_length=1, description="Unique identifier for the user conversation"
    )

    user_message: str = Field(
        ..., min_length=1, description="User's food-related question"
    )

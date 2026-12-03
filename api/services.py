from langchain_core.messages import HumanMessage


def process_image(image_path, request, workflow):
    config = {"configurable": {"thread_id": request.user_id}}
    input_state = {
        "request_type": "image",
        "image_path": image_path,
        "model_type": request.model_type,
        "user_choice": request.user_choice,
    }
    result = workflow.invoke(input_state, config=config)

    return result["response"]


def process_chat(request, workflow):

    config = {"configurable": {"thread_id": request.user_id}}

    input_state = {
        "request_type": "chat",
        "user_message": request.user_message,
        "messages": [HumanMessage(content=request.user_message)],
    }

    result = workflow.invoke(input_state, config=config)

    return result["response"]

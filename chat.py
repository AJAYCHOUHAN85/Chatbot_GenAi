
from typing import Annotated
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv
load_dotenv()


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

# Define the state (shared memory)
class State(TypedDict):
    messages: Annotated[list, add_messages]
    


# Build the graph
graph_builder = StateGraph(State)

# Define the chatbot function (a graph node)
def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

# Add the node to the graph
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

# Compile the graph
graph = graph_builder.compile()



# Non-streaming version of chatbot
def run_chatbot_once(user_input: str):
    result = graph.invoke({
        "messages": [{"role": "user", "content": user_input}]
    })
    # print(list(add_messages))
    # Print the assistant's last message
    print("Assistant:", result["messages"][-1].content)


# Chat loop
while True:
    try:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        run_chatbot_once(user_input)
    
    except:
        # fallback for environments without input()
        user_input = "What do you know about LangGraph?"
        print("User:", user_input)
        run_chatbot_once(user_input)
        break




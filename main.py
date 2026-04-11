from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv
load_dotenv()


import os
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
# from tavily import TavilyClient
from langchain_tavily import TavilySearch

# tavily = TavilyClient()
# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches over internet
#     Args: 
#         query: The query to search for
#     Returns:
#         The search result
#     """
#     return tavily.search(query=query)

class Source(BaseModel):
    """Scheme for a source used by the agent"""

    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Scheme for agent response with answer and sources"""

    answer:str = Field(description="The agent's answer to the query")
    sources: List[Source] = Field(default_factory=list, description="List of sources used to generate the anwers")

# model_name = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0,
    )
# tools = [search]
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def ask_weather(question: str):
    return agent.invoke({
        "messages": [
            HumanMessage(content=question)
        ]
    })


def main():
    print("Hello from langchain-course!")
    result = ask_weather("search for 3 job posting for an ai engineer using langchain in the bangalore on linkedin and list their detail")
    print(result)


if __name__ == "__main__":
    main()

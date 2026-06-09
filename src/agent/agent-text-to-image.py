from langchain.agents import create_agent
from langchain_community.agent_toolkits.load_tools import load_tools

from agent.my_llm import deepseek_llm, openai_llm, google_llm

# tools = load_tools(["dalle-image-generator"], llm=deepseek_llm)
#
#
# agent = create_agent(
#     model=deepseek_llm,
#     tools=tools,
#     system_prompt="You are a helpful assistant.",
# )
#
# inputs = {"messages": [{"role": "user", "content": "生成一张关于猫的图片"}]}
#
# result = agent.invoke(inputs)
# print(result["messages"][-1].content)

from langchain.tools import tool
from langchain.agents import create_agent
from agent.my_llm import google_llm
import requests

@tool
def generate_image(prompt: str) -> str:
    """Generate an image from a text prompt, returns the image URL."""
    encoded = requests.utils.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded}"
    return f"Image URL: {url}"

agent = create_agent(
    model=google_llm,
    tools=[generate_image],
    system_prompt="This is a cute British Shorthair kitten with a round face, big eyes, fluffy golden-brown fur, a white belly, small and round ears, a pink nose, and black paw pads. It is lying on a soft, textured surface, with its head tilted slightly in curiosity, gazing up. The background is slightly blurred, focusing on the kitten's cute features, creating a warm and comfortable overall atmosphere.",
)

inputs = {"messages": [{"role": "user", "content": "生成一张关于猫的图片"}]}
result = agent.invoke(inputs)
print(result["messages"][-1].content)

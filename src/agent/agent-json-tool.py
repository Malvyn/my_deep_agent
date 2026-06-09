import os

import yaml
from langchain_community.agent_toolkits import JsonToolkit, create_json_agent
from langchain_community.tools.json.tool import JsonSpec

from agent.my_llm import google_llm

current_dir = os.path.dirname(os.path.abspath(__file__))
openapi_path = os.path.join(current_dir, "..", "..", "openapi.yaml")

with open(openapi_path, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

json_spec = JsonSpec(dict_=data, max_value_length=4000)
json_toolkit = JsonToolkit(spec=json_spec)  # ✅ fixed

json_agent_executor = create_json_agent(
    llm=google_llm,
    toolkit=json_toolkit,
    verbose=True,
)

json_agent_executor.invoke(
    "What are the required parameters in the request body to the /completions endpoint?"
)


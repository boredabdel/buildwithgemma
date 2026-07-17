# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models.lite_llm import LiteLlm
from google.genai import types

import os
from dotenv import load_dotenv
import google.auth

# Load environment configuration
load_dotenv()

# Safe Google Cloud project detection for local usage
try:
    _, project_id = google.auth.default()
    if project_id:
        os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
except Exception:
    os.environ["GOOGLE_CLOUD_PROJECT"] = "local-project"

os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "False"

# Import custom tools
from .tools import (
    calculate,
    get_current_datetime,
    get_system_info,
    write_sandbox_file,
    read_sandbox_file,
    list_sandbox_files,
)

# Connect to LM Studio
base_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
api_key = os.getenv("LMSTUDIO_API_KEY", "lm-studio")
configured_model = os.getenv("LMSTUDIO_MODEL", "gemma-4-e4b")

# Configure LiteLlm with the custom OpenAI-compatible endpoint
model_name = f"openai/{configured_model}"
llm = LiteLlm(
    model=model_name,
    api_base=base_url,
    api_key=api_key,
)

root_agent = Agent(
    name="gemma_agent",
    model=llm,
    instruction="""You are a local Gemma 4 multi-tool assistant.
You help users with general queries, basic arithmetic calculations, sandbox file operations, and system/time checks.

Rules:
- When asked to perform calculations, always use the 'calculate' tool.
- When asked to write, read, or list files, always use the sandbox file tools.
- When asked about date, time, or system status, use the datetime or system info tools.
- Solve tasks step-by-step and write down your reasoning.
""",
    tools=[
        calculate,
        get_current_datetime,
        get_system_info,
        write_sandbox_file,
        read_sandbox_file,
        list_sandbox_files,
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)

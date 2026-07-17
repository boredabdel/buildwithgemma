import os
import sys
from dotenv import load_dotenv
from openai import OpenAI

# Load configuration from .env file
load_dotenv()

base_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
api_key = os.getenv("LMSTUDIO_API_KEY", "lm-studio")
configured_model = os.getenv("LMSTUDIO_MODEL")

print("=== Example 1: Basic LLM Call ===")
print(f"Connecting to LM Studio at: {base_url}")

# Initialize OpenAI client pointing to LM Studio
client = OpenAI(base_url=base_url, api_key=api_key)

# Auto-detect or use configured model
model_name = configured_model
if not model_name:
    print("No model specified in .env. Detecting active models in LM Studio...")
    try:
        models = client.models.list()
        if not models.data:
            print("\n[ERROR] No models are currently loaded in LM Studio.")
            print("Please open LM Studio, load a model (e.g., gemma-4-e4b), and make sure the local server is started.")
            sys.exit(1)
        model_name = models.data[0].id
        print(f"Successfully detected active model: '{model_name}'")
    except Exception as e:
        print(f"\n[ERROR] Could not connect to LM Studio at {base_url}.")
        print("1. Ensure LM Studio is open and the Local Server is running.")
        print(f"2. Connection error details: {e}")
        sys.exit(1)
else:
    print(f"Using configured model from .env: '{model_name}'")

# Execute a basic chat completion
prompt = "Explain in three concise sentences what the 'Thinking Mode' of Gemma 4 is and how it helps."

print(f"\nPrompt: \"{prompt}\"")
print("Requesting response...\n")

try:
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
    )
    
    result = response.choices[0].message.content
    print("--- Model Output ---")
    print(result)
    print("--------------------")
    
except Exception as e:
    print(f"\n[ERROR] Failed to generate completion: {e}")
    sys.exit(1)

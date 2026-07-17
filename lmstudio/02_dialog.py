import os
import sys
import re
from dotenv import load_dotenv
from openai import OpenAI

# Load configuration from .env file
load_dotenv()

base_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
api_key = os.getenv("LMSTUDIO_API_KEY", "lm-studio")
configured_model = os.getenv("LMSTUDIO_MODEL")

print("=== Example 2: Structured Dialogue & Thinking Mode ===")

# Initialize OpenAI client pointing to LM Studio
client = OpenAI(base_url=base_url, api_key=api_key)

# Auto-detect or use configured model
model_name = configured_model
if not model_name:
    try:
        models = client.models.list()
        if not models.data:
            print("\n[ERROR] No models are currently loaded in LM Studio.")
            sys.exit(1)
        model_name = models.data[0].id
    except Exception as e:
        print(f"\n[ERROR] Could not connect to LM Studio: {e}")
        sys.exit(1)

print(f"Using active model: '{model_name}'")

# Define the dialogue roles
# System instruction sets the model's behavior/persona.
# To trigger Gemma 4's reasoning (Thinking Mode), we can instruct the model to do so.
system_prompt = (
    "You are a helpful software engineering mentor. Explain concepts using concrete everyday analogies. "
    "Always formulate your step-by-step chain of reasoning inside a thinking block."
)

# User query requiring logic
user_prompt = "Explain what a 'race condition' is in multi-threaded programming."

# Formulate the message sequence
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt}
]

print(f"\n--- Dialogue Configuration ---")
print(f"System Persona: {system_prompt}")
print(f"User Query: {user_prompt}")
print("------------------------------\n")

print("Requesting response (streaming live output)...")

try:
    # We request a stream so we can see the token generation in real time.
    # This is especially helpful for thinking models, as they can spend time reasoning
    # before outputting the final response.
    stream = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.4,
        stream=True
    )
    
    full_response = ""
    print("\n--- Live Output Stream ---")
    for chunk in stream:
        content = chunk.choices[0].delta.content
        if content:
            print(content, end="", flush=True)
            full_response += content
    print("\n--------------------------\n")
    
    # Gemma 4 marks its reasoning path using control delimiters:
    # Start: <|channel>thought
    # End: <channel|> or sometimes it flows to the end of the text.
    # We also handle general <thought> tags as fallback for other models.
    
    # Check for Gemma 4 native reasoning tags
    thought_match = re.search(r"<\|channel>thought(.*?)(?:<channel\|>|$)", full_response, re.DOTALL)
    if not thought_match:
        # Fallback for standard thinking tags
        thought_match = re.search(r"<thought>(.*?)(?:</thought>|$)", full_response, re.DOTALL)
        
    if thought_match:
        thought_content = thought_match.group(1).strip()
        # Clean up the final answer by removing the thinking block
        final_answer = full_response.replace(thought_match.group(0), "").strip()
        
        # Display the parsed sections
        print("=== Parsed Dialogue Components ===")
        print("\n🧠 [Internal Reasoning Process]")
        # Print reasoning in gray/italic to indicate background thought
        print(f"\033[3;90m{thought_content}\033[0m")
        
        print("\n💬 [Final Model Answer]")
        print(final_answer)
        print("==================================")
    else:
        print("=== Complete Response ===")
        print("(No explicit thinking block delimiters detected)")
        print(full_response)
        print("=========================")

except Exception as e:
    print(f"\n[ERROR] Failed to run dialogue: {e}")
    sys.exit(1)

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

# ANSI color codes for rich terminal output
COLOR_CYAN = "\033[96m"
COLOR_GREEN = "\033[92m"
COLOR_GRAY_ITALIC = "\033[3;90m"
COLOR_RESET = "\033[0m"

print(f"{COLOR_CYAN}=== Example 3: Multi-turn Chat Loop (With Thinking Clean-up) ==={COLOR_RESET}")

# Initialize OpenAI client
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
print("Type 'exit' or 'quit' to end the conversation.\n")

# Start chat history with system instruction.
# We instruct the model to think before responding.
messages = [
    {
        "role": "system",
        "content": (
            "You are a concise, helpful coding assistant. "
            "To solve complex problems, write your reasoning in a thinking block."
        )
    }
]

def clean_thought_block(text: str) -> str:
    """
    Strips the thinking blocks (<|channel>thought...<channel|> or <thought>...</thought>)
    from the text to clean up history before sending it back to the model.
    """
    # Strip Gemma 4 native format
    cleaned = re.sub(r"<\|channel>thought(.*?)(?:<channel\|>|$)", "", text, flags=re.DOTALL)
    # Strip standard thinking tag format
    cleaned = re.sub(r"<thought>(.*?)(?:</thought>|$)", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()

def extract_thought_and_answer(text: str):
    """
    Splits the text into reasoning (thought) and final answer.
    """
    gemma_match = re.search(r"<\|channel>thought(.*?)(?:<channel\|>|$)", text, re.DOTALL)
    if gemma_match:
        return gemma_match.group(1).strip(), text.replace(gemma_match.group(0), "").strip()
        
    tag_match = re.search(r"<thought>(.*?)(?:</thought>|$)", text, re.DOTALL)
    if tag_match:
        return tag_match.group(1).strip(), text.replace(tag_match.group(0), "").strip()
        
    return None, text.strip()

while True:
    try:
        # Prompt user for input
        user_input = input(f"{COLOR_CYAN}User > {COLOR_RESET}").strip()
        
        if not user_input:
            continue
            
        if user_input.lower() in ["exit", "quit"]:
            print(f"\n{COLOR_CYAN}Goodbye!{COLOR_RESET}")
            break
            
        # Append user message to history
        messages.append({"role": "user", "content": user_input})
        
        print(f"\n{COLOR_GREEN}Assistant > {COLOR_RESET}", end="", flush=True)
        
        # Call chat completions with streaming
        stream = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.5,
            stream=True
        )
        
        full_output = ""
        for chunk in stream:
            content = chunk.choices[0].delta.content
            if content:
                print(content, end="", flush=True)
                full_output += content
        print("\n")
        
        # Split thought and answer
        thought, answer = extract_thought_and_answer(full_output)
        
        # CRITICAL BEST PRACTICE:
        # When preserving multi-turn chat history for thinking models:
        # Do NOT feed the raw generated thinking blocks back into the model's context.
        # Save only the clean final answer as the assistant's response.
        # This keeps the context window clean and prevents the model from mimicking 
        # or getting confused by historical thought tracks.
        messages.append({"role": "assistant", "content": answer})
        
    except KeyboardInterrupt:
        print(f"\n\n{COLOR_CYAN}Session ended by keyboard interrupt. Goodbye!{COLOR_RESET}")
        break
    except Exception as e:
        print(f"\n[ERROR] An error occurred: {e}\n")

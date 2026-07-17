# Local Gemma 4 Examples for LM Studio

This directory contains a suite of Python examples designed to help you explore and experiment with **Gemma 4** running locally on **LM Studio**.

These examples leverage the OpenAI-compatible API hosted by LM Studio and utilize **`uv`** for lightweight, robust Python virtual environments and dependency management.

---

## Prerequisites

1. **LM Studio** installed and running.
2. **Gemma 4** model loaded in LM Studio (e.g., `gemma-4-e4b` or a larger variant).
3. **Local Server Started** in LM Studio (default port: `1234`).
4. **Python 3.9+** and **`uv`** installed on your system.

---

## Quick Start

### 1. Configure Connection Settings
By default, the scripts point to `http://localhost:1234/v1` and will **automatically detect** whichever active model is loaded in LM Studio.

If you need to customize the server URL or lock the execution to a specific model ID, copy the example environment file and edit it:
```bash
cp .env.example .env
```
Inside `.env`:
```ini
LMSTUDIO_BASE_URL=http://localhost:1234/v1
LMSTUDIO_API_KEY=lm-studio
LMSTUDIO_MODEL=             # Leave blank for auto-detection, or fill with a specific model name
```

### 2. Run the Examples
Use `uv run` to automatically create a virtual environment, install dependencies, and execute each script:

#### 1. Basic LLM Call
A simple prompt and completion showing connection configuration and active model auto-detection.
```bash
uv run 01_basic_llm_call.py
```

#### 2. Dialogue & Thinking Mode Parsing
Demonstrates using system messages and user prompts. It streams the model's output in real time and programmatically splits the Gemma 4 **Thinking Process** (internal reasoning) from the **Final Response**.
```bash
uv run 02_dialog.py
```

#### 3. Interactive Multi-turn Chat
A terminal-based chat client. It maintains a conversation history and follows the **Gemma 4 Best Practice** of stripping reasoning traces (`<|channel>thought...<channel|>`) from previous turns before feeding the history back into the model to avoid context bloat or corruption.
```bash
uv run 03_multiturn_conversation.py
```

#### 4. Vision-Enabled Image Processing App
Processes local images with Gemma 4 Vision.
* **CLI Mode**: Analyze an image from the terminal:
  ```bash
  uv run 04_image_processor.py --image path/to/your/image.jpg --prompt "Describe the contents of this image."
  ```
* **Web UI Mode**: Launch a premium-themed Gradio browser interface:
  ```bash
  uv run 04_image_processor.py
  ```
  *(Opens on [http://127.0.0.1:7860](http://127.0.0.1:7860))*

---

## Under the Hood: Gemma 4 Highlights

### Active Model Auto-Detection
Instead of hardcoding a model name, the examples query LM Studio's `/v1/models` endpoint:
```python
models = client.models.list()
model_name = models.data[0].id
```
This ensures the scripts work immediately regardless of which specific GGUF model you load.

### Chat History Cleaning
To prevent context corruption in multi-turn dialogues, reasoning blocks must be stripped from previous assistant messages:
```python
# Strip the reasoning trace so the model doesn't get confused by its own historical thinking
cleaned_reply = re.sub(r"<\|channel>thought(.*?)(?:<channel\|>|$)", "", raw_response, flags=re.DOTALL)
```
This is fully implemented in `03_multiturn_conversation.py`.

### Multimodal Vision Processing
For `04_image_processor.py`, local images are base64-encoded and transmitted as data URLs in the chat completion payload:
```python
messages = [
    {
        "role": "user",
        "content": [
            { "type": "text", "text": "Describe this image" },
            { "type": "image_url", "image_url": { "url": f"data:image/jpeg;base64,{base64_image}" } }
        ]
    }
]
```

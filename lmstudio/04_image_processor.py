import os
import sys
import re
import base64
import argparse
from dotenv import load_dotenv
from openai import OpenAI
#import gradio as gr

# Load configuration from .env file
load_dotenv()

base_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
api_key = os.getenv("LMSTUDIO_API_KEY", "lm-studio")
configured_model = os.getenv("LMSTUDIO_MODEL")

# Initialize OpenAI client pointing to LM Studio
client = OpenAI(base_url=base_url, api_key=api_key)

def get_active_model():
    """Detects and returns the currently loaded model in LM Studio."""
    global configured_model
    if configured_model:
        return configured_model
    try:
        models = client.models.list()
        if models.data:
            return models.data[0].id
    except Exception as e:
        print(f"[WARNING] Could not auto-detect model: {e}")
    return "gemma-4"

def encode_image(image_path):
    """Encodes a local image to base64."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def parse_reasoning(text):
    """Splits thinking/reasoning process from the final response."""
    # Check for Gemma 4 native reasoning tags: <|channel>thought ... <channel|>
    thought_match = re.search(r"<\|channel>thought(.*?)(?:<channel\|>|$)", text, re.DOTALL)
    if not thought_match:
        # Fallback for standard tags
        thought_match = re.search(r"<thought>(.*?)(?:</thought>|$)", text, re.DOTALL)
        
    if thought_match:
        thought_content = thought_match.group(1).strip()
        final_answer = text.replace(thought_match.group(0), "").strip()
        return thought_content, final_answer
    
    return None, text.strip()

def process_image(image_path, user_prompt, model_name):
    """Sends the base64-encoded image and prompt to the model."""
    if not image_path:
        return "Please upload an image.", ""
        
    try:
        base64_image = encode_image(image_path)
    except Exception as e:
        return f"Error reading image file: {e}", ""

    # Construct the OpenAI-compatible multimodal payload
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": user_prompt
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    }
                }
            ]
        }
    ]

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.4,
            max_tokens=2048
        )
        
        raw_output = response.choices[0].message.content
        thought, answer = parse_reasoning(raw_output)
        return answer, thought or "No thought log generated."
    except Exception as e:
        return f"[ERROR] Failed to process image: {e}", ""

# PRESETS
PRESET_PROMPTS = {
    "Describe Image": "Provide a detailed description of this image, highlighting key elements, colors, and layout.",
    "Extract Text (OCR)": "Transcribe any text visible in this image. Maintain the original layout and line breaks where possible.",
    "Identify Objects": "Identify the primary objects, people, or subjects in this image and describe their spatial relation.",
    "Custom Query": ""
}

# --- CLI Mode ---
def run_cli(image_path, prompt):
    model = get_active_model()
    print(f"\nProcessing Image: '{image_path}' using '{model}'...")
    print(f"Prompt: '{prompt}'\n")
    
    answer, thought = process_image(image_path, prompt, model)
    
    if thought and thought != "No thought log generated.":
        print("🧠 [Reasoning Trace]")
        print(thought)
        print("\n" + "="*40 + "\n")
        
    print("💬 [Response]")
    print(answer)

# --- Gradio UI Mode ---
def launch_ui():
    model_name = get_active_model()
    
    # Custom CSS for rich premium dark-mode styling and modern look
    css = """
    body { background-color: #0b0f19; font-family: 'Inter', sans-serif; }
    .gradio-container { max-width: 1200px !important; margin: 0 auto; }
    h1 { font-weight: 800; background: linear-gradient(90deg, #2dd4bf, #3b82f6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .sidebar-card { border-radius: 12px; background-color: #1e293b; border: 1px solid #334155; padding: 20px; box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1); }
    .response-card { border-radius: 12px; background-color: #0f172a; border: 1px solid #1e293b; padding: 20px; }
    .submit-btn { background: linear-gradient(135deg, #14b8a6, #0ea5e9) !important; color: white !important; border: none !important; font-weight: 600 !important; }
    .submit-btn:hover { filter: brightness(1.1); transform: translateY(-1px); transition: all 0.2s ease-in-out; }
    """

    with gr.Blocks(theme=gr.themes.Soft(primary_hue="teal", secondary_hue="blue", neutral_hue="slate"), css=css) as demo:
        gr.Markdown(
            """
            # 🖼️ Local Gemma 4 Image Processing Studio
            Analyze local images using your local Gemma 4 vision-capable model running on LM Studio.
            """
        )

        with gr.Row():
            # Inputs Column
            with gr.Column(scale=5, elem_classes="sidebar-card"):
                image_input = gr.Image(type="filepath", label="Upload Local Image", interactive=True)
                
                preset_dropdown = gr.Dropdown(
                    choices=list(PRESET_PROMPTS.keys()),
                    value="Describe Image",
                    label="Analysis Mode"
                )
                
                prompt_input = gr.Textbox(
                    value=PRESET_PROMPTS["Describe Image"],
                    label="Analysis Prompt",
                    lines=3,
                    placeholder="Enter what you want to ask about the image..."
                )
                
                # Dynamic update of prompt input when preset dropdown changes
                def update_prompt(preset):
                    return PRESET_PROMPTS[preset]
                preset_dropdown.change(update_prompt, inputs=[preset_dropdown], outputs=[prompt_input])

                model_display = gr.Textbox(
                    value=model_name,
                    label="Active LM Studio Model (Detected)",
                    interactive=False
                )

                submit_btn = gr.Button("Analyze Image", elem_classes="submit-btn")

            # Outputs Column
            with gr.Column(scale=7):
                with gr.Tabs():
                    with gr.TabItem("💬 Answer"):
                        answer_output = gr.Markdown(
                            value="*The model's answer will appear here.*",
                            elem_classes="response-card"
                        )
                    with gr.TabItem("🧠 Reasoning"):
                        thought_output = gr.Markdown(
                            value="*The step-by-step thinking process will be captured here.*",
                            elem_classes="response-card"
                        )

        # Trigger processing
        submit_btn.click(
            fn=process_image,
            inputs=[image_input, prompt_input, model_display],
            outputs=[answer_output, thought_output]
        )

        gr.Markdown(
            """
            ---
            *Note: Ensure LM Studio server is running at standard port `1234` with a vision-compatible model (e.g. `gemma-4-e4b`) loaded.*
            """
        )

    demo.launch(server_name="127.0.0.1", server_port=7860)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local Image Processing App with Gemma 4 Vision.")
    parser.add_argument("--image", type=str, help="Path to a local image file for CLI mode.")
    parser.add_argument("--prompt", type=str, default="Describe this image in detail.", help="Custom text prompt (CLI mode).")
    parser.add_argument("--ui", action="store_true", help="Force launch the interactive Gradio Web UI.")
    
    args = parser.parse_args()
    
    if args.image:
        # CLI Mode
        run_cli(args.image, args.prompt)
    elif args.ui or len(sys.argv) == 1:
        # Web UI Mode
        print("Starting Gradio Web UI on http://127.0.0.1:7860 ...")
        launch_ui()
    else:
        parser.print_help()

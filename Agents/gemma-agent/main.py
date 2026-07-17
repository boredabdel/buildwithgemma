import asyncio
import os
import sys
from dotenv import load_dotenv

# Load env variables from .env
load_dotenv()

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# Import the root_agent from our app
from app.agent import root_agent

async def main():
    print("==================================================")
    print("      Gemma 4 ADK Local Agent Demo CLI            ")
    print("==================================================")
    
    # Check if LM Studio URL is set
    base_url = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1")
    model_name = os.getenv("LMSTUDIO_MODEL", "gemma-4-e4b")
    print(f"Connecting to LM Studio at: {base_url}")
    print(f"Target Model: {model_name}")
    print("Type 'exit' or 'quit' to end the session.\n")

    # Initialize ADK components
    session_service = InMemorySessionService()
    session_id = "demo-session-1"
    user_id = "demo-user"
    
    try:
        await session_service.create_session(
            app_name="app", 
            user_id=user_id, 
            session_id=session_id
        )
    except Exception as e:
        print(f"[Warning] Session creation warning: {e}")

    runner = Runner(
        agent=root_agent, 
        app_name="app", 
        session_service=session_service
    )

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting. Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("Goodbye!")
            break

        print("\nAgent: ", end="", flush=True)

        new_message = types.Content(
            role="user", 
            parts=[types.Part.from_text(text=user_input)]
        )

        try:
            async for event in runner.run_async(
                user_id=user_id,
                session_id=session_id,
                new_message=new_message,
            ):
                # 1. Print any text chunks streamed by the model
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if part.text:
                            print(part.text, end="", flush=True)
                            
                # 2. Print tool calls if the model requests them
                func_calls = event.get_function_calls()
                if func_calls:
                    for call in func_calls:
                        args_str = ", ".join(f"{k}={v}" for k, v in call.args.items()) if isinstance(call.args, dict) else str(call.args)
                        print(f"\n⚙️  [Calling Tool] {call.name}({args_str})")
                        
                # 3. Print tool responses when they are returned
                func_responses = event.get_function_responses()
                if func_responses:
                    for resp in func_responses:
                        print(f"↩️  [Tool Response] {resp.response}")
            
            print() # Print a newline at the end of the turn
            
        except Exception as e:
            print(f"\n[ERROR] Failed to run agent invocation: {e}")
            print("Please make sure LM Studio is open and the model is loaded.")

if __name__ == "__main__":
    # Ensure event loop runs correctly
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nExiting. Goodbye!")


import os
import math
from pathlib import Path
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain.agents import create_agent

# Load API Key
script_dir = Path(__file__).resolve().parent
load_dotenv(script_dir / ".env")

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY not found in .env file")

# 1. Initialize Model
model = init_chat_model("google_genai:gemini-3.8-flash")

# 2. Define Tools
@tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    return a * b


@tool
def divide(a: float, b: float) -> str:
    """Divide the first number by the second."""
    if b == 0:
        return "Error: Cannot divide by zero"
    return str(a / b)


@tool
def square_root(number: float) -> str:
    """Calculate the square root of a number."""
    if number < 0:
        return "Error: Cannot take square root of a negative number"
    return str(math.sqrt(number))


tools = [add, multiply, divide, square_root]

print("=== Available Tools ===")
for t in tools:
    print(f"  • {t.name}: {t.description}")
print()

# 3. Create Agent
agent = create_agent(
    model=model,
    tools=tools,
)

# 4. Run Agent
def run_agent(question: str):
    print(f"\n🧑 User: {question}")
    print("-" * 60)

    result = agent.invoke({
        "messages": [("user", question)]
    })

    print("🔎 Clean Agent Execution Trace")
    print("-" * 60)

    step = 1

    for msg in result["messages"]:

        if msg.type == "human":
            print(f"{step}. User asked:")
            print(f"   {msg.content}")
            step += 1

        elif msg.type == "ai" and getattr(msg, "tool_calls", None):
            for tool_call in msg.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]

                print(f"{step}. Agent decision:")
                print(f"   I need to use the tool: {tool_name}")
                print(f"   Tool input: {tool_args}")
                step += 1

        elif msg.type == "tool":
            print(f"{step}. Tool observation:")
            print(f"   Tool returned: {msg.content}")
            step += 1

        elif msg.type == "ai" and msg.content:
            print(f"{step}. Final answer:")
            print(f"   {msg.content}")
            step += 1

    print("=" * 60)


# Test Cases

run_agent("What is 42 + 58?")

run_agent("What is 15 multiplied by 8, then divided by 3?")

run_agent(
    "I have a rectangle with width 12 and height 7. "
    "What is its area, and what is the square root of that area?"
)

run_agent("What is 100 divided by 0?")

print("✅ Agent demo complete! Next: try 03_search_agent.py")

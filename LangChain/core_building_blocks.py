
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool


# ==========================================================
# LangChain for AI Agents — Companion Code
# Lesson 1: Core Building Blocks
# Models, Prompts, Chains, Output Parsers, Memory, Tools
# ==========================================================

# Load environment variables
script_dir = Path(__file__).resolve().parent
env_path = script_dir / ".env"
load_dotenv(dotenv_path=env_path)

print("GOOGLE_API_KEY found:", bool(os.getenv("GOOGLE_API_KEY")))


# ==========================================================
# 1. MODELS — The Reasoning Engine
# ==========================================================

print("\n[1] Initializing Gemini Model...", flush=True)

model = init_chat_model("google_genai:gemini-3.8-flash")

response = model.invoke("What is LangChain in one sentence?")

print("\n=== Model Response ===")
print(response.content)
print()


# ==========================================================
# 2. PROMPT TEMPLATES — Steering the Model
# ==========================================================

simple_template = PromptTemplate(
    input_variables=["topic"],
    template="Explain {topic} to a complete beginner in 2-3 sentences."
)

formatted = simple_template.format(topic="AI agents")

print("=== Formatted Prompt ===")
print(formatted)
print()


# Chat Prompt Template
chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful coding tutor. Keep answers short and clear."),
    ("human", "Explain {concept} with a simple Python example.")
])

messages = chat_template.format_messages(
    concept="list comprehension"
)

print("=== Chat Messages ===")
for msg in messages:
    print(f"  [{msg.type}]: {msg.content[:80]}...")
print()


# ==========================================================
# 3. CHAINS — Connecting Components with LCEL
# ==========================================================

print("[3] Running Chain...", flush=True)

chain = chat_template | model | StrOutputParser()

result = chain.invoke({"concept": "for loops"})

print("\n=== Chain Output ===")
print(result)
print()


# ==========================================================
# 4. MEMORY — Giving the Model Context
# ==========================================================

memory = InMemoryChatMessageHistory()

memory.add_message(
    HumanMessage(content="My name is Alex and I'm learning LangChain")
)

memory.add_message(
    AIMessage(content="Nice to meet you, Alex! LangChain is a great choice.")
)

memory.add_message(
    HumanMessage(content="What tools should I learn first?")
)

memory.add_message(
    AIMessage(
        content="Start with PromptTemplates and simple chains, "
                "then move to tools and agents."
    )
)

print("=== Memory Contents ===")
for msg in memory.messages:
    print(f"  [{msg.type}]: {msg.content[:80]}...")
print()


chat_with_memory = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful tutor. Use the conversation history "
        "to personalize your responses."
    ),
    ("placeholder", "{history}"),
    ("human", "{question}")
])

chain_with_memory = chat_with_memory | model | StrOutputParser()

print("[4] Running Memory Chain...", flush=True)

result = chain_with_memory.invoke({
    "history": memory.messages,
    "question": "What was my name again?"
})

print("\n=== Memory-Aware Response ===")
print(result)
print()


# ==========================================================
# 5. TOOLS — Giving the Model Abilities
# ==========================================================

@tool
def calculate_bmi(weight_kg: float, height_m: float) -> str:
    """Calculate Body Mass Index (BMI) given weight in kg and height in meters."""

    bmi = weight_kg / (height_m ** 2)

    if bmi < 18.5:
        category = "underweight"
    elif bmi < 25:
        category = "normal weight"
    elif bmi < 30:
        category = "overweight"
    else:
        category = "obese"

    return f"BMI: {bmi:.1f} ({category})"


@tool
def get_word_count(text: str) -> int:
    """Count the number of words in a given text string."""

    return len(text.split())


# Bind tools to the model
model_with_tools = model.bind_tools([
    calculate_bmi,
    get_word_count
])

print("[5] Requesting Tool Call...", flush=True)

response = model_with_tools.invoke(
    "What's the BMI for someone who is 70kg and 1.75m tall?"
)

print("\n=== Tool Call Response ===")
print(response.tool_calls)

# Execute the requested tool
for tool_call in response.tool_calls:

    if tool_call["name"] == "calculate_bmi":
        tool_result = calculate_bmi.invoke(tool_call["args"])

    elif tool_call["name"] == "get_word_count":
        tool_result = get_word_count.invoke(tool_call["args"])

    else:
        continue

    print("\n=== Tool Execution Result ===")
    print(tool_result)



print("\nAll core concepts demonstrated!")
print("Next: first_agent.py")

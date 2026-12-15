
import os
import asyncio
import warnings

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient

warnings.filterwarnings("ignore", category=UserWarning)

load_dotenv()

model = init_chat_model("google_genai:gemini-3.8-flash")


async def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    server_path = os.path.join(current_dir, "mcp_math_server.py")

    client = MultiServerMCPClient({
        "math": {
            "command": "python",
            "args": [server_path],
            "transport": "stdio",
        }
    })

    tools = await client.get_tools()

    print("=" * 55)
    print("MCP Agent — Google Gemini Flash")
    print("=" * 55)

    print(f"\nFound {len(tools)} tools from MCP server:\n")

    for tool in tools:
        print(f"Tool: {tool.name}: {tool.description[:60]}...")

    print()

    agent = create_agent(model=model, tools=tools)

    async def run_agent(question: str):
        print(f"\nUser: {question}")
        print("-" * 50)

        result = await agent.ainvoke({
            "messages": [("user", question)]
        })

        for msg in result["messages"]:
            if msg.type == "human":
                continue

            elif msg.type == "ai":
                if msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        print(
                            f"Agent calling tool: "
                            f"{tool_call['name']}({tool_call['args']})"
                        )
                elif msg.content:
                    print(f"Agent answer: {msg.content}")

            elif msg.type == "tool":
                content = msg.content

                if isinstance(content, list):
                    texts = [
                        item["text"]
                        for item in content
                        if isinstance(item, dict) and "text" in item
                    ]
                    content = ", ".join(texts) if texts else str(content)

                print(f"Tool result: {content}")

        print("=" * 55)
        print()

    await run_agent("What is 42 + 58?")

    await run_agent(
        "What is 15 multiplied by 8, then divided by 3? "
        "First multiply 15 by 8, then divide that result by 3."
    )

    await run_agent(
        "I have a rectangle with width 12 and height 7. "
        "What is its area, and what is the square root of that area?"
    )

    await run_agent("What is 100 divided by 0?")

    print("MCP Agent demo complete!\n")

    print("KEY TAKEAWAY:")
    print("The tools are discovered dynamically from the MCP server.")
    print("Google Gemini Flash acts as the reasoning model.")
    print("The MCP server provides reusable mathematical tools.")


if __name__ == "__main__":
    asyncio.run(main())

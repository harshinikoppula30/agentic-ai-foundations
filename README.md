# Agentic AI Foundations

This repository contains my hands-on learning and practical implementations of Agentic AI concepts. It includes Python programs and experiments using LangChain and Model Context Protocol (MCP).

The goal of this repository is to understand how AI agents work, how they interact with tools, and how external tools can be integrated into AI applications.

## Technologies Used

- Python
- LangChain
- LangGraph
- Google Gemini
- Model Context Protocol (MCP)
- FastMCP

## Repository Structure

```text
agentic-ai-foundations/
│
├── LangChain/
│   ├── core_building_blocks.py
│   └── first_agent.py
│
├── MCP/
│   ├── first_agent_with_mcp.py
│   └── mcp_math_server.py
│
└── README.md
```

## Topics Covered

### 1. LangChain

Exploring LangChain fundamentals and building AI agents.

- Core building blocks of LangChain
- Prompt templates and chat models
- Agent creation using `create_agent()`
- Tool integration
- ReAct (Reasoning and Acting) agent pattern
- Google Gemini integration

### 2. Model Context Protocol (MCP)

Learning how MCP enables AI applications to connect with external tools and services.

- Introduction to MCP architecture
- Creating MCP servers using FastMCP
- Exposing Python functions as MCP tools
- Connecting MCP servers with LangChain agents
- Discovering and invoking tools dynamically
- Implementing a math MCP server with addition, multiplication, division, and square root operations

## Setup and Installation

**1. Clone the repository**

```bash
git clone https://github.com/harshinikoppula30/agentic-ai-foundations.git
cd agentic-ai-foundations
```

**2. Create a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**3. Install dependencies**

Install the required packages based on the individual Python programs.

```bash
pip install langchain langchain-google-genai langgraph mcp
```

**4. Configure API keys**

Create a `.env` file in the project directory and add your Google Gemini API key:

```env
GOOGLE_API_KEY=your_api_key_here
```

Never commit API keys or sensitive credentials to GitHub.

**5. Run the programs**

Navigate to the relevant folder and execute the Python files.

Example:

```bash
python LangChain/core_building_blocks.py
```

## Learning Progress

This repository is continuously updated as I explore more concepts and build practical implementations in Agentic AI.

## Author

**Harshini Koppula**

- GitHub: [harshinikoppula30](https://github.com/harshinikoppula30)

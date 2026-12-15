
from mcp.server.fastmcp import FastMCP
import math
import sys

mcp = FastMCP("Math")


@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    return a + b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    print(f"[math-server] multiply(a={a}, b={b})", file=sys.stderr)
    return a * b


@mcp.tool()
def divide(a: float, b: float) -> str:
    """Divide the first number by the second."""
    if b == 0:
        return "Error: Cannot divide by zero"
    print(f"[math-server] divide(a={a}, b={b})", file=sys.stderr)
    return str(a / b)


@mcp.tool()
def square_root(number: float) -> str:
    """Calculate the square root of a number."""
    if number < 0:
        return "Error: Cannot take square root of a negative number"
    return str(math.sqrt(number))


if __name__ == "__main__":
    mcp.run(transport="stdio")

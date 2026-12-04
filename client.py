from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_groq import ChatGroq
import asyncio

from dotenv import load_dotenv
load_dotenv()


async def main():
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python",
                "args": ["math_server.py"],
                "transport": "stdio"
            },
            "weather": {
                "url": "http://localhost:8000/mcp",
                "transport": "streamable_http"
            },
        }
    )

    import os
    os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

    tools = await client.get_tools()
    model = ChatGroq(model="openai/gpt-oss-20b")
    agent = create_agent(
        model=model,
        tools=tools
    )

    math_response = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "What is (3 + 5) * 7?"}]}
    )

    weather_response = await agent.ainvoke(
        {"messages": [
            {"role": "user", "content": "What's the weather in Paris?"}]}
    )

    print(f"math_response: {math_response["messages"][-1].content}")
    print(f"weather_response: {weather_response["messages"][-1].content}")


asyncio.run(main())

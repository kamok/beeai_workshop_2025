import os
import asyncio
from datetime import date
from dotenv import load_dotenv
from beeai_framework.agents.requirement import RequirementAgent
from beeai_framework.memory import UnconstrainedMemory
from beeai_framework.tools import Tool, tool
from beeai_framework.tools.search.duckduckgo import DuckDuckGoSearchTool
from beeai_framework.tools.search.wikipedia import WikipediaTool, WikipediaToolInput
from beeai_framework.tools.think import ThinkTool
from beeai_framework.middleware.trajectory import GlobalTrajectoryMiddleware
from beeai_framework.backend import ChatModel, ChatModelParameters
from beeai_framework.agents.requirement.requirements import ConditionalRequirement

# Load environment variables
load_dotenv()

# Define tools
think_tool = ThinkTool()
search_tool = DuckDuckGoSearchTool()

@tool
async def wikipedia_tool(query: str) -> str:
    """Search factual and historical information on Wikipedia."""
    tool = WikipediaTool(language="en")
    response = await tool.run(WikipediaToolInput(query=query, full_text=False))
    return response.get_text_content()

# Set up the agent
def setup_agent():
    todays_date = date.today().strftime("%B %d, %Y")
    instruct_prompt = f"""You help field marketing teams prep for conferences by answering questions on companies that they need to prepare to talk to. You produce quick and actionable briefs, doing your best to answer the user's question.

    Today's date is {todays_date}.

    Tools:
    - ThinkTool: Helps you plan and reason before you act.
    - DuckDuckGoSearchTool: Use this tool to collect current information.
    - wikipedia_tool: Use this tool to get company/org history.
    - internal_document_search: Use this tool for internal notes.

    Basic Rules:
    - Be concise and practical.
    - Favor recent info; flag older items.
    - If you don't know, say so. Don't make things up.
    """

    memory = UnconstrainedMemory()
    
    agent = RequirementAgent(
        llm=ChatModel.from_name("ollama:granite4:tiny-h", ChatModelParameters(temperature=0)),
        instructions=instruct_prompt,
        memory=memory,
        tools=[think_tool, search_tool, wikipedia_tool],
        middlewares=[GlobalTrajectoryMiddleware(included=[Tool])],
    )
    
    return agent

async def main():
    agent = setup_agent()
    question = "I'm planning on meeting the Moderna rep at the next conference. Give me a one pager and remind me where we left off on previous discussions."
    response = await agent.run(question)
    print(response.last_message.text)

if __name__ == "__main__":
    asyncio.run(main())
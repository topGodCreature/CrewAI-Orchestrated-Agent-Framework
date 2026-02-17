"""
Minimal CrewAI test for the tool_agent (Email Agent) using Gemini LLM.
This file does NOT modify your existing agents or pipeline.
It simply imports your tool agent and runs it via CrewAI Crew for a test query.
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agent.tool_agent import EmailTool
from crewai import Agent
from crewai.crew import Crew
from crewai.task import Task
import os
from dotenv import load_dotenv
load_dotenv()

GEMINI_MODEL = 'gemini/gemini-1.5-pro'  # Use LiteLLM model string for Gemini

# Create a CrewAI agent with Gemini LLM
agent = Agent(
    role="Email Agent",
    goal="Send emails for the user",
    backstory=(
        "I am responsible solely for sending emails on behalf of the user. "
        "When using the email tool, always provide the input as a single string in the format: 'to, subject, body'. "
        "Example: 'bob@example.com, Subject, Body of the email.'"
    ),
    tools=[EmailTool()],
    verbose=True,
    llm=GEMINI_MODEL,
    allow_llm=True
)

task = Task(
    description="Send a test email using the provided input in the format: 'to, subject, body'",
    agent=agent,
    expected_output="A status dict indicating success or error."
)

crew = Crew(
    agents=[agent],
    tasks=[task]
)

def main():
    direct_input = "send me an email"
    test_input = {"query": direct_input}
    result = crew.kickoff(inputs=test_input)
    print("="*60)
    print("1) USER INPUT:")
    print(direct_input)
    print("-"*60)
    print("2) CrewAI AGENT:")
    print(f"Role: {agent.role}")
    print(f"Goal: {agent.goal}")
    print(f"Backstory: {agent.backstory}")
    print("-"*60)
    print("3) CrewAI TASK:")
    print(f"Description: {task.description}")
    print("-"*60)
    print("4) FINAL OUTPUT:")
    print(result)
    print("="*60)

if __name__ == "__main__":
    main()

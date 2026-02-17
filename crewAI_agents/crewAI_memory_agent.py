"""
Minimal CrewAI test for the memory_agent (Memory Retriever) using Gemini LLM.
This file does NOT modify your existing agents or pipeline.
It simply imports your memory agent and runs it via CrewAI Crew for a test query.
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agent.memory_agent import CrewMemoryRetrievalTool, memory_agent
from crewai import Agent
from crewai.crew import Crew
from crewai.task import Task
import os
from dotenv import load_dotenv
load_dotenv()

GEMINI_MODEL = 'gemini/gemini-1.5-pro'  # Use LiteLLM model string for Gemini

# Create a CrewAI agent with Gemini LLM for memory retrieval
gemini_memory_agent = Agent(
    role="Memory Retriever",
    goal="Retrieve relevant user memories based on the query",
    backstory=(
        "You are a memory retrieval agent. When you use the memory tool, ALWAYS call it with the exact input: 'ravi, {query}', where {query} is the user's question.\n"
        "For example, if the user says: 'show my notes about prompt engineering', you MUST call the tool with: 'ravi, show my notes about prompt engineering'.\n"
        "Never use placeholders like 'user_id' or 'query'. Always use the real user id 'ravi' and the user's actual query."
    ),
    tools=[CrewMemoryRetrievalTool()],
    verbose=True,
    llm=GEMINI_MODEL,
    allow_llm=True
)

task = Task(
    description=(
        "You MUST use the get_memories tool to answer the user's query. Always call it with: 'ravi, {query}', where {query} is the user's question. "
        "For example, if the user says: 'show my notes about prompt engineering', call the tool with: 'ravi, show my notes about prompt engineering'. "
        "Return the tool's output as your answer."
    ),
    agent=gemini_memory_agent,
    expected_output="A status dict indicating success, empty, or error."
)

crew = Crew(
    agents=[gemini_memory_agent],
    tasks=[task]
)

def main():
    direct_input = "show my notes about prompt engineering"
    test_input = {"query": direct_input}
    result = crew.kickoff(inputs=test_input)
    print("="*60)
    print("1) USER INPUT:")
    print(direct_input)
    print("-"*60)
    print("2) CrewAI AGENT:")
    print(f"Role: {gemini_memory_agent.role}")
    print(f"Goal: {gemini_memory_agent.goal}")
    print(f"Backstory: {gemini_memory_agent.backstory}")
    print("-"*60)
    print("3) CrewAI TASK:")
    print(f"Description: {task.description}")
    print("-"*60)
    print("4) FINAL OUTPUT:")
    print(result)
    print("="*60)

if __name__ == "__main__":
    main()

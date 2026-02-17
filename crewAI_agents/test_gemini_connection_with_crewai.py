"""
Test Gemini LLM connection using the CrewAI LLM interface.
This file verifies that Gemini can be invoked via CrewAI using the API key in your .env file.
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from dotenv import load_dotenv
load_dotenv()

from crewai import Agent, Task, Crew

# Use the Gemini model string as expected by CrewAI (via LiteLLM)
GEMINI_MODEL = 'gemini/gemini-1.5-pro'

# Create a minimal CrewAI agent that just echoes a prompt using Gemini
agent = Agent(
    role="Echo Agent",
    goal="Echo the user's prompt using Gemini LLM",
    backstory="You are a simple agent that repeats back whatever the user says.",
    tools=[],
    verbose=True,
    llm=GEMINI_MODEL,
    allow_llm=True
)

def main():
    prompt = "Hello Gemini! Are you working via CrewAI?"
    task = Task(
        description=f"Repeat the following prompt: '{prompt}'",
        agent=agent,
        expected_output="The same prompt, or a confirmation from Gemini."
    )
    crew = Crew(
        agents=[agent],
        tasks=[task]
    )
    print("[CrewAI Gemini Test] Running Crew with Gemini LLM...")
    result = crew.kickoff()
    print("[CrewAI Gemini Test] Crew result:")
    print(result)

if __name__ == "__main__":
    main()

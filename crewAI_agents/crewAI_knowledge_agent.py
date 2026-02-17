"""
Test file for CrewAI Knowledge Agent with Gemini LLM.
Retrieves relevant AI research papers from the arXiv RAG index based on a user question.
"""
import os
from dotenv import load_dotenv
load_dotenv()
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from agent.knowledge_agent import KnowledgeRetrievalTool
from crewai import Agent, Task, Crew

GEMINI_MODEL = 'gemini/gemini-1.5-pro'  # Use LiteLLM model string for Gemini

gemini_knowledge_agent = Agent(
    role="Knowledge Retriever",
    goal="Retrieve relevant AI research papers and factual knowledge from the arXiv knowledge base.",
    backstory=(
        "You are a knowledge retrieval agent. When you receive a question, you MUST ALWAYS call the knowledge tool with the question as input—do not just think or reason, always use the tool. "
        "For example, if the user says: 'What are the latest papers on prompt engineering?', you must call the tool with: 'What are the latest papers on prompt engineering?'. "
        "Never answer directly, always use the tool to get the answer."
    ),
    tools=[KnowledgeRetrievalTool()],
    verbose=True,
    llm=GEMINI_MODEL,
    allow_llm=True
)

task = Task(
    description=(
        "You MUST use the knowledge_retrieval tool to answer the user's question: '{query}'. "
        "Do not just think—always call the tool with the user's question as input. "
        "Return the tool's output as your answer."
    ),
    agent=gemini_knowledge_agent,
    expected_output="A status dict indicating success, empty, or error."
)

crew = Crew(
    agents=[gemini_knowledge_agent],
    tasks=[task]
)

def main():
    direct_input = "What are the latest papers on prompt engineering?"
    test_input = {"query": direct_input}
    result = crew.kickoff(inputs=test_input)
    print("="*60)
    print("1) USER INPUT:")
    print(direct_input)
    print("-"*60)
    print("2) CrewAI AGENT:")
    print(f"Role: {gemini_knowledge_agent.role}")
    print(f"Goal: {gemini_knowledge_agent.goal}")
    print(f"Backstory: {gemini_knowledge_agent.backstory}")
    print("-"*60)
    print("3) CrewAI TASK:")
    print(f"Description: {task.description}")
    print("-"*60)
    print("4) FINAL OUTPUT:")
    print(result)
    print("="*60)

if __name__ == "__main__":
    main()

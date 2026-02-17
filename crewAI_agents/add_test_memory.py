"""
Quick script to add a memory for testing CrewMemoryRetrievalTool.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from agent.memory_agent import CrewMemoryRetrievalTool

def main():
    user_id = "ravi"
    memory_text = "Prompt engineering is the practice of designing and refining prompts to get the best results from language models."
    tool = CrewMemoryRetrievalTool()
    tool.add_memory(user_id, memory_text)
    print(f"Added memory for user '{user_id}': {memory_text}")

if __name__ == "__main__":
    main()

# Conversational Agent: Synthesizes outputs from tool, memory, and knowledge agents using an LLM (Gemini)

import os
from crewai import Agent
from utils.gemini_connection import call_gemini

class SynthesizeTool:
    name = "synthesize_response"
    description = "Synthesizes a final response from agent outputs using Gemini."

    def __init__(self, system_prompt):
        self.system_prompt = system_prompt

    def _run(self, user_query, context, agent_outputs, session_history=None, session_window_size=3):
        prompt = self.system_prompt + "\n"
        if session_history:
            for prev_user, prev_assistant in session_history[-session_window_size:]:
                prompt += f"User: {prev_user}\nAssistant: {prev_assistant}\n"
        prompt += f"\n# User Query:\n{user_query}\n"
        prompt += f"# Intent:\n{getattr(context, 'intent', getattr(context, 'intent_query', ''))}\n"
        prompt += f"# Action Type:\n{getattr(context, 'action_type', '')}\n"

        # Add memory context if available
        if agent_outputs.get('memory'):
            mem = agent_outputs['memory']
            mem_result = mem.get('result') or "No relevant memory found."
            prompt += f"\n# Memory Context:\n{mem_result}\n"

        # Add knowledge context if available
        if agent_outputs.get('knowledge'):
            know = agent_outputs['knowledge']
            know_result = know.get('result') or "No relevant research found."
            prompt += f"\n# Research Summary:\n{know_result}\n"

        # Add tool context if available
        if agent_outputs.get('tool'):
            tool = agent_outputs['tool']
            tool_result = tool.get('result') or "No action taken."
            prompt += f"\n# Action Taken:\n{tool_result}\n"

        prompt += "\nSynthesize all the above into a single, user-friendly response."
        return call_gemini(prompt)

# CrewAI-compatible Conversational Agent
def get_conversational_agent(prompt_path=None):
    if prompt_path is None:
        prompt_path = os.path.join(os.path.dirname(__file__), '../prompts/contextiq_master_prompt.txt')
    with open(prompt_path, 'r') as f:
        system_prompt = f.read()
    synthesize_tool = SynthesizeTool(system_prompt)
    return Agent(
        role="Conversational Synthesizer",
        goal="Synthesize all agent outputs into a single, context-aware, user-friendly response.",
        backstory="I combine the results of specialized agents to provide a clear, actionable, and helpful answer to the user.",
        tools=[synthesize_tool],
        verbose=True,
        llm=None,
        allow_llm=False
    )

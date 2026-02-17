import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from input.context import PipelineContext
from input.semantic_parser import SemanticParser
from utils.embedding import EmbeddingService

from agent.conversational_agent import SynthesizeTool
from agent.tool_agent import tool_agent
from agent.memory_agent import memory_agent
from agent.knowledge_agent import knowledge_agent

from input.agent_executor import AgentExecutor

# Paths to FAISS index and metadata
INTENT_INDEX_PATH = "input/index/intent_index.faiss"
INTENT_METADATA_PATH = "input/index/intent_metadata.json"

embedding_service = EmbeddingService()
semantic_parser = SemanticParser(INTENT_INDEX_PATH, INTENT_METADATA_PATH)

agent_executor = AgentExecutor(tool_agent, memory_agent, knowledge_agent)

def run_pipeline(user_id, query_text):
    print(f"\nUser Query: {query_text}")
    print()
    context = PipelineContext(user_id, query_text)
    context.embedding = embedding_service.embed_query(query_text)
    context = semantic_parser.parse_query(context)
    print(f"Matched Intent Example: {context.intent_query}")
    print(f"Agents Required: {context.agents_required}")
    context = agent_executor.execute(context)
    print("Pipeline complete.\n")
    # Gather agent outputs for synthesis
    agent_outputs = {}
    if hasattr(context, 'tool_result') and context.tool_result:
        agent_outputs['tool'] = context.tool_result
    if hasattr(context, 'memory_chunks') and context.memory_chunks:
        agent_outputs['memory'] = context.memory_chunks
    if hasattr(context, 'knowledge_chunks') and context.knowledge_chunks:
        agent_outputs['knowledge'] = context.knowledge_chunks
    # Synthesize final response using SynthesizeTool directly
    prompt_path = os.path.join(os.path.dirname(__file__), 'prompts/contextiq_master_prompt.txt')
    with open(prompt_path, 'r') as f:
        system_prompt = f.read()
    synthesizer = SynthesizeTool(system_prompt)
    final_response = synthesizer._run(
        user_query=query_text,
        context=context,
        agent_outputs=agent_outputs
    )
    print("\nFinal Synthesized Response:\n", final_response)

    # --- Prompt user for feedback rating (1-5) ---
    try:
        user_feedback = input("Please rate this response (1-5): ")
        user_feedback = int(user_feedback)
        if user_feedback not in [1, 2, 3, 4, 5]:
            print("Invalid rating, storing as null.")
            user_feedback = None
    except Exception:
        user_feedback = None

    # --- Trim agent_outputs for smaller logs ---
    trimmed_outputs = {}
    for k, v in agent_outputs.items():
        if isinstance(v, dict):
            trimmed_outputs[k] = {
                'agent': v.get('agent'),
                'status': v.get('status'),
                'result': v.get('result')
            }
        else:
            trimmed_outputs[k] = v

    # --- Feedback logging ---
    from feedback.feedback_logger import log_feedback
    # Log in standard .jsonl
    log_feedback(
        user_id=user_id,
        query=query_text,
        matched_intent=getattr(context, 'intent_query', None),
        agents_used=context.agents_required if hasattr(context, 'agents_required') else [],
        agent_outputs=trimmed_outputs,
        final_response=final_response,
        user_feedback=user_feedback
    )
    # Log in pretty .jsonl for human-friendly review
    log_feedback(
        user_id=user_id,
        query=query_text,
        matched_intent=getattr(context, 'intent_query', None),
        agents_used=context.agents_required if hasattr(context, 'agents_required') else [],
        agent_outputs=trimmed_outputs,
        final_response=final_response,
        user_feedback=user_feedback,
        pretty=True
    )
    return context

if __name__ == "__main__":
    # Demo/test queries
    test_queries = [
        ("test_receiver", "Using my previous notes on prompt engineering, summarize the latest Arxiv research and email an internal update to the team")
    ]
    for user_id, query in test_queries:
        run_pipeline(user_id, query)

import json
from datetime import datetime
import os

FEEDBACK_LOG_PATH = "feedback_log.jsonl"
FEEDBACK_LOG_PRETTY_PATH = "feedback_log_pretty.jsonl"

def log_feedback(user_id, query, matched_intent, agents_used, agent_outputs, final_response, user_feedback=None, pretty=False):
    entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "user_id": user_id,
        "query": query,
        "matched_intent": matched_intent,
        "agents_used": agents_used,
        "agent_outputs": agent_outputs,
        "final_response": final_response,
        "user_feedback": user_feedback
    }
    log_path = FEEDBACK_LOG_PATH if not pretty else FEEDBACK_LOG_PRETTY_PATH
    # Always write in the feedback folder
    with open(log_path, 'a') as f:
        if pretty:
            f.write(json.dumps(entry, indent=2) + '\n')
        else:
            f.write(json.dumps(entry) + '\n')

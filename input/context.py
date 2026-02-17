class PipelineContext:
    """Context object for agentic pipeline, aligned with intent bank and agent structure."""

    def __init__(self, user_id=None, query_text=None):
        self.user_id = user_id
        self.query_text = query_text
        self.embedding = None  # To be set by embedding service

        # Populated by SemanticParser
        self.intent_query = None       # Closest matching intent example from intent bank
        self.agents_required = []      # List of agent/tool names (e.g., ["tool"], ["memory"], ["knowledge"])

        # For downstream agent/tool execution
        self.memory_chunks = []
        self.knowledge_chunks = []
        self.tool_result = None
        self.response_text = None
        self.agent_output = None  # Placeholder for agent output

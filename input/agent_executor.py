class AgentExecutor:
    def __init__(self, tool_agent, memory_agent, knowledge_agent):
        self.agent_map = {
            "tool": tool_agent,
            "memory": memory_agent,
            "knowledge": knowledge_agent
        }

    def execute(self, context):
        from feedback.feedback_logger import log_feedback
        for agent_type in context.agents_required:
            agent = self.agent_map.get(agent_type)
            if agent_type == "tool":
                tool = agent.tools[0]
                # Compose input as 'to, subject, body'
                to = context.user_id or os.getenv("GMAIL_FROM_EMAIL")
                subject = f"Demo Email for: {context.user_id}"
                body = f"Automated test for: {context.query_text}"
                tool_input = f"{to}, {subject}, {body}"
                result = tool._run(tool_input)
                context.tool_result = result
                print(f"[ToolAgent] Output: {result}")
            elif agent_type == "memory":
                # Compose input as 'user_id, query'
                mem_input = f"{context.user_id}, {context.query_text}"
                result = agent.tools[0]._run(mem_input)
                context.memory_chunks = result
                print(f"[MemoryAgent] Output: {result}")
            elif agent_type == "knowledge":
                # Pass only the query string
                result = agent.tools[0]._run(context.query_text)
                context.knowledge_chunks = result
                print(f"[KnowledgeAgent] Output: {result}")
        print("[Pipeline] Agent execution complete.")
        return context

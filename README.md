
# CrewAI Agents: From Traditional Pipeline to Agentic Orchestration

Welcome to the story of our journey building, evolving, and integrating intelligent agents for real-world tasks—culminating in a robust, CrewAI-powered system. This README is not just documentation; it is a narrative of design, experimentation, and engineering, with technical depth and practical context at every step.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Traditional Pipeline: Building the Core Agents](#traditional-pipeline-building-the-core-agents)
    - [Unified Context and Embedding](#unified-context-and-embedding)
    - [The Three Core Agents](#the-three-core-agents)
    - [Visual Flow of Traditional Agents](#visual-flow-of-traditional-agents)
    - [Synthesis: LLM-Driven Output](#synthesis-llm-driven-output)
    - [Screenshots: Traditional Flow](#screenshots-traditional-flow)
3. [CrewAI Integration: Agentic Orchestration](#crewai-integration-agentic-orchestration)
    - [CrewAI Agent Test Scripts](#crewai-agent-test-scripts)
    - [Screenshots: CrewAI Flow](#screenshots-crewai-flow)
4. [Technical Deep Dive](#technical-deep-dive)
    - [Email Agent: Real Gmail Integration](#email-agent-real-gmail-integration)
    - [Memory Agent: Semantic Memory with Qdrant](#memory-agent-semantic-memory-with-qdrant)
    - [Knowledge Agent: Real-Time RAG with arXiv](#knowledge-agent-real-time-rag-with-arxiv)
5. [Feedback Logging and Analysis](#feedback-logging-and-analysis)
6. [Codebase Structure](#codebase-structure)
7. [.env and Configuration](#env-and-configuration)
8. [References & Conversation History](#references--conversation-history)

---

## Project Overview
This repository chronicles our journey from a traditional, tightly-coupled agent pipeline to a modular, CrewAI-based agentic system. We tackled real-world tasks—sending emails, retrieving user memories, and fetching up-to-date research knowledge—by building specialized agents and evolving them for orchestration, reliability, and extensibility.

---

## Technologies Used

- **Python 3.11+**
- **CrewAI**
- **LiteLLM**
- **Gemini LLM**
- **Qdrant**
- **FAISS**
- **arXiv API**
- **Gmail SMTP**
- **Markdown**
- **Jupyter Notebook (optional)**

---

## 🧭 System Architecture Overview

The following diagram offers a high-level view of the system design. CrewAI orchestrates specialized agents that interact with external services like Qdrant (memory), FAISS (knowledge), Gmail (email), and arXiv (research). Gemini LLM synthesizes outputs, and feedback is logged for iterative improvement.

<img src="assets/architecture_overview_dark.png" alt="System Architecture Overview" width="600"/>

---

## Traditional Pipeline: Building the Core Agents

### Unified Context and Embedding
- All agents shared a unified context object.
- Embedding used for memory (Qdrant) and knowledge (FAISS).

### The Three Core Agents
1. **Email Agent**
2. **Memory Agent**
3. **Knowledge Agent**

### 🔁 Visual Flow of Traditional Agents
The diagram below shows how user input flows through the three core agents — Email, Memory, and Knowledge — which then feed into Gemini for final synthesis. A feedback loop helps the system continuously improve.

<img src="assets/traditional_pipeline_dark.png" alt="Traditional Agent Flow" width="600"/>

### Synthesis: LLM-Driven Output
- Gemini LLM synthesized a unified response after all agents ran.

### Screenshots: Traditional Flow

#### 1. Email Agent Output
<img src="assets/email_agent.png" alt="Email Agent Output (Traditional)" width="600"/>
<img src="assets/Gmail_agent.png" alt="Gmail Inbox Confirmation (Traditional)" width="600"/>

#### 2. Memory Agent Output
<img src="assets/memory_agent.png" alt="Memory Agent Output (Traditional)" width="600"/>

#### 3. Knowledge Agent Output
<img src="assets/RAG_agent.png" alt="Knowledge Agent Output (Traditional)" width="600"/>

#### 4. Synthesized Output
<img src="assets/synthesized_output.png" alt="Final Synthesized Output (Traditional)" width="600"/>

---

## CrewAI Integration: Agentic Orchestration

### Why CrewAI?
- Declarative agent orchestration
- Modular workflows

### CrewAI Agent Test Scripts
- `crewAI_tool_agent.py`
- `crewAI_memory_agent.py`
- `crewAI_knowledge_agent.py`
- `test_gemini_connection_with_crewai.py`

### Screenshots: CrewAI Flow

#### 1. Email Agent Output (CrewAI)
<img src="assets/crewAI_email_agent.png" alt="Email Agent (CrewAI)" width="600"/>

#### 2. Memory Agent Output (CrewAI)
<img src="assets/crewAI_memory_agent.png" alt="Memory Agent (CrewAI)" width="600"/>

#### 3. Knowledge Agent Output (CrewAI)
<img src="assets/crewAI_RAG_agent.png" alt="Knowledge Agent (CrewAI)" width="600"/>

### 💬 Example Prompts

Here are some sample queries that demonstrate the system's real-world capabilities:

- "What did I say about LangGraph last week?"
- "Summarize recent arXiv research on vector databases."
- "Email my findings to the engineering team."

---

## Technical Deep Dive

### Email Agent: Real Gmail Integration
- Utilizes real Gmail SMTP credentials stored in `.env` to send emails.
- Takes in structured input (`to`, `subject`, `body`) and routes it through the `EmailTool`.
- Fully compatible with CrewAI orchestration and manual invocation.
- This was the first agent tested in both traditional and CrewAI flows for real-world actionability.

### Memory Agent: Semantic Memory with Qdrant
- Captures user queries and generated responses at each interaction step.
- Embeds and stores them into Qdrant, a fast and scalable vector database.
- When invoked, performs semantic search using vector similarity to retrieve the most contextually relevant memories.
- Enhances personalization and recall capabilities of the system over time.

### Knowledge Agent: Real-Time RAG with arXiv
- Periodically queries the arXiv API for research paper metadata (title, abstract, authors).
- Text is chunked, embedded using Sentence Transformers, and stored in FAISS for rapid semantic retrieval.
- Supports Retrieval Augmented Generation (RAG) workflows by providing up-to-date research insights in natural language form.
- Ensures the assistant can cite credible, real-time external knowledge when answering technical questions.

---

## Feedback Logging and Analysis

- Logged each interaction as JSONL
- Analyzed patterns and improved prompts/tools

#### Feedback Analysis Summary
<img src="assets/feedback_analysis.png" alt="Feedback Statistics" width="600"/>

---

## Codebase Structure
```
crewAI_core/           # Core agent/tool class definitions
crewAI_agents/         # Agent test scripts and runners
utils/                 # Embedding, Gemini connection, etc.
rag/                   # Knowledge base and retrieval logic
assets/                # Screenshots for documentation
main.py                # Entrypoint (if used)
.env.example           # Example configuration (do not commit secrets!)
requirements.txt       # Python dependencies
```

---

## .env and Configuration
```env
GMAIL_FROM_EMAIL=your_email@gmail.com
GMAIL_APP_PASSWORD=your_app_password
GMAIL_RECEIVER_EMAIL=receiver_email@gmail.com
GEMINI_API_KEY=your_gemini_api_key
...
```

---

## References & Conversation History
- Prompt tuning and tool integration refined iteratively
- Unified agents under CrewAI
- All decisions grounded in test runs and logs

---

## How to Run
```bash
# 1. Clone the repo and set up your `.env`
cp .env.example .env

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run any agent test script
python crewAI_agents/crewAI_tool_agent.py
python crewAI_agents/crewAI_memory_agent.py
python crewAI_agents/crewAI_knowledge_agent.py
```

---

## Final Thoughts

This repo isn't just code—it's a blueprint for building **modular AI agents** that learn, interact, and orchestrate intelligently. We hope it inspires your own creations.

---

## 📬 Contact Me

If you found this project useful, inspiring, or have any questions — feel free to connect!

- 🧑‍💼 **Raviteja Kunapareddy**
- 📧 Email: [ravitejakunapareddy09@gmail.com](mailto:ravitejakunapareddy09@gmail.com)
- 🌐 LinkedIn: [linkedin.com/in/ravi-kunapareddy](https://www.linkedin.com/in/ravi-kunapareddy/)
- 💼 Portfolio: [github.com/RaviKunapareddy/RaviKunapareddy](https://github.com/RaviKunapareddy/RaviKunapareddy)

*Let’s build smarter systems together — one intelligent agent at a time.* 🚀


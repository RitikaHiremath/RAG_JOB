"""
Google ADK Agent Layer

Wraps the LangGraph ATS pipeline as a Google ADK tool-using agent.
The ADK agent handles session management and multi-turn conversation,
delegating ATS analysis to the LangGraph graph.
"""

import os
from dotenv import load_dotenv
load_dotenv()

try:
    from google.adk.agents import Agent
    from google.adk.tools import FunctionTool
    ADK_AVAILABLE = True
except ImportError:
    ADK_AVAILABLE = False

from langchain_core.messages import HumanMessage
from backend.graph.ats_graph import get_graph
from backend.rag.core import list_ingested_jds


# ---------------------------------------------------------------------------
# Tool functions (called by ADK agent)
# ---------------------------------------------------------------------------
def analyze_ats_match(query: str, company: str = None) -> str:
    """
    Analyze ATS match between uploaded resume and job descriptions.
    Returns score, missing keywords, and rewritten bullet points.

    Args:
        query: The user's analysis request (e.g. 'Score my resume against Google JD')
        company: Optional company name to filter JDs
    """
    graph = get_graph()
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "query": query,
        "query_type": "",
        "jd_chunks": [],
        "resume_chunks": [],
        "ats_result": None,
        "response": "",
        "company_filter": company,
    }
    result = graph.invoke(initial_state)
    return result["response"]


def list_job_descriptions() -> str:
    """
    List all job descriptions that have been uploaded and indexed.
    Returns company names, roles, and document IDs.
    """
    jds = list_ingested_jds()
    if not jds:
        return "No job descriptions uploaded yet. Please upload JDs via the /upload/jd endpoint."
    lines = [f"- {j['company']} | {j['role']} (id: {j['doc_id'][:8]}...)" for j in jds]
    return "Indexed Job Descriptions:\n" + "\n".join(lines)


def answer_jd_question(question: str, company: str = None) -> str:
    """
    Answer a specific question about a job description using RAG retrieval.

    Args:
        question: The question about the JD (e.g. 'What tech stack does Bosch require?')
        company: Optional company name to search within
    """
    graph = get_graph()
    initial_state = {
        "messages": [HumanMessage(content=question)],
        "query": question,
        "query_type": "jd_question",
        "jd_chunks": [],
        "resume_chunks": [],
        "ats_result": None,
        "response": "",
        "company_filter": company,
    }
    result = graph.invoke(initial_state)
    return result["response"]


# ---------------------------------------------------------------------------
# ADK Agent
# ---------------------------------------------------------------------------
def create_adk_agent():
    """Create a Google ADK agent with ATS analysis tools."""
    if not ADK_AVAILABLE:
        return None

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None

    tools = [
        FunctionTool(analyze_ats_match),
        FunctionTool(list_job_descriptions),
        FunctionTool(answer_jd_question),
    ]

    agent = Agent(
        model="gemini-1.5-flash",  # free tier
        name="JD ATS Analyzer",
        description=(
            "An AI career assistant that analyzes job descriptions against resumes, "
            "computes ATS scores, identifies missing keywords, and rewrites bullet points "
            "to maximize match rates."
        ),
        instruction=(
            "You help job seekers optimize their resumes for ATS systems. "
            "When asked to score or analyze, use analyze_ats_match. "
            "When asked what jobs are available, use list_job_descriptions. "
            "When asked about specific JD requirements, use answer_jd_question. "
            "Always be direct and specific — no sugarcoating."
        ),
        tools=tools,
    )
    return agent


# Fallback: direct graph call when ADK is not available
class FallbackAgent:
    """Direct LangGraph agent — used when Google ADK is not installed."""

    def __init__(self):
        self.graph = get_graph()
        self.history = []

    def chat(self, message: str) -> str:
        self.history.append(HumanMessage(content=message))
        state = {
            "messages": self.history.copy(),
            "query": message,
            "query_type": "",
            "jd_chunks": [],
            "resume_chunks": [],
            "ats_result": None,
            "response": "",
            "company_filter": None,
        }
        result = self.graph.invoke(state)
        response = result["response"]
        from langchain_core.messages import AIMessage
        self.history.append(AIMessage(content=response))
        return response


def get_agent():
    """Return ADK agent if available, else fallback LangGraph agent."""
    adk = create_adk_agent()
    if adk:
        return adk
    return FallbackAgent()

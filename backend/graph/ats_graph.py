"""
LangGraph Graph: JD ATS Analyzer

Nodes:
  classify  -> routes query type
  retrieve  -> pulls JD + resume chunks from Chroma
  score_ats -> computes ATS score, missing keywords, rewrites
  respond   -> generates conversational response
  memory    -> handles follow-up / context questions

Flow:
  classify -> [retrieve | memory | respond]
  retrieve -> score_ats -> respond
"""

import os
import json
from typing import TypedDict, Annotated, Optional
import operator

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

from .llm import get_llm
from backend.rag.core import retrieve_jd_chunks, retrieve_resume_chunks


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class ATSState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    query: str
    query_type: str           # "ats_score" | "jd_question" | "resume_question" | "general"
    jd_chunks: list[dict]
    resume_chunks: list[dict]
    ats_result: Optional[dict]
    response: str
    company_filter: Optional[str]


# ---------------------------------------------------------------------------
# Node: Classify
# ---------------------------------------------------------------------------
def classify_node(state: ATSState) -> ATSState:
    llm = get_llm()
    query = state["query"]

    prompt = f"""Classify this user query into exactly one category. Reply with JSON only.

Categories:
- "ats_score": user wants ATS score, match analysis, keyword gaps, or rewritten bullets
- "jd_question": user is asking about a specific job description (requirements, skills, company info)
- "resume_question": user is asking about their resume content
- "general": general career advice, greetings, or unrelated

Query: {query}

Reply format: {{"type": "ats_score", "company_filter": null}}
company_filter: extract company name if mentioned, else null
"""

    result = llm.invoke(prompt)
    try:
        raw = result.content.strip().replace("```json", "").replace("```", "")
        parsed = json.loads(raw)
        query_type = parsed.get("type", "general")
        company_filter = parsed.get("company_filter")
    except Exception:
        query_type = "general"
        company_filter = None

    return {**state, "query_type": query_type, "company_filter": company_filter}


# ---------------------------------------------------------------------------
# Node: Retrieve
# ---------------------------------------------------------------------------
def retrieve_node(state: ATSState) -> ATSState:
    query = state["query"]
    company = state.get("company_filter")

    jd_chunks = retrieve_jd_chunks(query, n_results=6, company=company)
    resume_chunks = retrieve_resume_chunks(query, n_results=4)

    return {**state, "jd_chunks": jd_chunks, "resume_chunks": resume_chunks}


# ---------------------------------------------------------------------------
# Node: ATS Score
# ---------------------------------------------------------------------------
def score_ats_node(state: ATSState) -> ATSState:
    llm = get_llm()

    jd_text = "\n\n".join(c["text"] for c in state["jd_chunks"])
    resume_text = "\n\n".join(c["text"] for c in state["resume_chunks"])

    if not jd_text:
        return {**state, "ats_result": {"error": "No job descriptions found. Please upload at least one JD."}}
    if not resume_text:
        return {**state, "ats_result": {"error": "No resume found. Please upload your resume first."}}

    prompt = f"""You are a brutal ATS optimizer with 15 years of recruiting experience.

JOB DESCRIPTION (relevant sections):
{jd_text}

RESUME (relevant sections):
{resume_text}

USER QUERY: {state["query"]}

Analyze the match and respond with ONLY valid JSON in this exact format:
{{
  "score": 72,
  "score_reasoning": "1-2 sentence explanation",
  "critical_missing": ["keyword1", "keyword2"],
  "nice_to_have_missing": ["keyword3"],
  "strengths": ["what matches well"],
  "rewrites": [
    {{
      "original": "original bullet point or section",
      "improved": "rewritten version using JD language",
      "reason": "why this rewrite improves ATS match"
    }}
  ],
  "verdict": "Apply | Apply with fixes | Skip"
}}"""

    result = llm.invoke(prompt)
    try:
        raw = result.content.strip().replace("```json", "").replace("```", "")
        ats_result = json.loads(raw)
    except Exception:
        ats_result = {"raw_response": result.content}

    return {**state, "ats_result": ats_result}


# ---------------------------------------------------------------------------
# Node: Respond (general / JD / resume questions)
# ---------------------------------------------------------------------------
def respond_node(state: ATSState) -> ATSState:
    llm = get_llm()

    jd_context = "\n\n".join(c["text"] for c in state.get("jd_chunks", []))
    resume_context = "\n\n".join(c["text"] for c in state.get("resume_chunks", []))

    context_parts = []
    if jd_context:
        context_parts.append(f"RELEVANT JD CONTENT:\n{jd_context}")
    if resume_context:
        context_parts.append(f"RELEVANT RESUME CONTENT:\n{resume_context}")

    # Build conversation history (last 6 messages)
    history = ""
    recent = state["messages"][-6:] if len(state["messages"]) > 6 else state["messages"]
    for msg in recent:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        history += f"{role}: {msg.content}\n"

    prompt = f"""You are a career advisor and ATS expert helping a job seeker analyze job descriptions and optimize their resume.

{chr(10).join(context_parts)}

CONVERSATION HISTORY:
{history}

Current question: {state["query"]}

Answer concisely and specifically. If context is missing, say so clearly."""

    result = llm.invoke(prompt)
    return {**state, "response": result.content}


# ---------------------------------------------------------------------------
# Node: Format ATS response
# ---------------------------------------------------------------------------
def format_ats_node(state: ATSState) -> ATSState:
    ats = state.get("ats_result", {})

    if "error" in ats:
        return {**state, "response": ats["error"]}

    if "raw_response" in ats:
        return {**state, "response": ats["raw_response"]}

    score = ats.get("score", "N/A")
    reasoning = ats.get("score_reasoning", "")
    verdict = ats.get("verdict", "")
    critical = ats.get("critical_missing", [])
    nice = ats.get("nice_to_have_missing", [])
    strengths = ats.get("strengths", [])
    rewrites = ats.get("rewrites", [])

    lines = [
        f"**ATS Score: {score}/100** — {verdict}",
        f"\n{reasoning}",
    ]
    if strengths:
        lines.append(f"\n**Strengths:** {', '.join(strengths)}")
    if critical:
        lines.append(f"\n**Critical missing keywords:** {', '.join(critical)}")
    if nice:
        lines.append(f"\n**Nice-to-have missing:** {', '.join(nice)}")
    if rewrites:
        lines.append("\n**Suggested rewrites:**")
        for rw in rewrites[:3]:
            lines.append(f"\n> Original: {rw.get('original', '')}")
            lines.append(f"> Improved: {rw.get('improved', '')}")
            lines.append(f"> Why: {rw.get('reason', '')}")

    return {**state, "response": "\n".join(lines)}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
def route_after_classify(state: ATSState) -> str:
    qt = state.get("query_type", "general")
    if qt == "ats_score":
        return "retrieve_for_ats"
    elif qt in ("jd_question", "resume_question"):
        return "retrieve_for_qa"
    else:
        return "respond_general"


def route_after_retrieve_ats(state: ATSState) -> str:
    return "score_ats"


# ---------------------------------------------------------------------------
# Build Graph
# ---------------------------------------------------------------------------
def build_graph():
    graph = StateGraph(ATSState)

    graph.add_node("classify", classify_node)
    graph.add_node("retrieve_for_ats", retrieve_node)
    graph.add_node("retrieve_for_qa", retrieve_node)
    graph.add_node("score_ats", score_ats_node)
    graph.add_node("format_ats", format_ats_node)
    graph.add_node("respond_general", respond_node)
    graph.add_node("respond_qa", respond_node)

    graph.set_entry_point("classify")

    graph.add_conditional_edges("classify", route_after_classify, {
        "retrieve_for_ats": "retrieve_for_ats",
        "retrieve_for_qa": "retrieve_for_qa",
        "respond_general": "respond_general",
    })

    graph.add_edge("retrieve_for_ats", "score_ats")
    graph.add_edge("score_ats", "format_ats")
    graph.add_edge("format_ats", END)

    graph.add_edge("retrieve_for_qa", "respond_qa")
    graph.add_edge("respond_qa", END)
    graph.add_edge("respond_general", END)

    return graph.compile()


# Singleton
_compiled_graph = None

def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph

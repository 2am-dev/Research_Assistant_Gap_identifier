# main.py
from typing import TypedDict, List, Dict, Optional
from langgraph.graph import StateGraph, END
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress
import time

from agents.planner import PlannerAgent
from agents.retriever import RetrieverAgent
from agents.critic import CriticAgent
from agents.synthesizer import SynthesizerAgent
from tools.vector_store import VectorStore
from config import config

console = Console()

# ─────────────────────────────────────────────────
# State Schema - passed between all graph nodes
# ─────────────────────────────────────────────────

class ResearchState(TypedDict):
    # Input
    question: str
    
    # Planning
    sub_questions: List[Dict]
    research_angle: str
    
    # Retrieval
    all_sources: List[Dict]
    relevant_chunks: List[Dict]
    searched_queries: List[str]
    
    # Analysis
    findings_summary: str
    verification_result: Dict
    
    # Output
    draft: str
    final_report: str
    output_file: str
    
    # Control
    iteration: int
    sufficient: bool
    error: Optional[str]

# ─────────────────────────────────────────────────
# Graph Nodes
# ─────────────────────────────────────────────────

def plan_node(state: ResearchState) -> ResearchState:
    """Node 1: Decompose question into sub-questions"""
    console.print(Panel(
        f"[bold cyan]PLANNING[/bold cyan]\n{state['question']}",
        border_style="cyan"
    ))
    
    planner = PlannerAgent()
    result = planner.decompose(state["question"])
    
    return {
        **state,
        "sub_questions": result.get("sub_questions", []),
        "research_angle": result.get("research_angle", ""),
        "iteration": 0,
        "sufficient": False,
        "searched_queries": [],
        "all_sources": []
    }

def retrieve_node(state: ResearchState) -> ResearchState:
    """Node 2: Fetch information from all sources"""
    console.print(Panel(
        f"[bold yellow]RETRIEVING[/bold yellow] "
        f"(Iteration {state['iteration'] + 1})",
        border_style="yellow"
    ))
    
    # Vector store persists across iterations
    if not hasattr(retrieve_node, '_vector_store'):
        retrieve_node._vector_store = VectorStore()
    
    retriever = RetrieverAgent(retrieve_node._vector_store)
    
    # First iteration: use planned sub-questions
    # Follow-up iterations: use gap-identified queries
    if state["iteration"] == 0:
        retriever.retrieve_batch(state["sub_questions"])
    else:
        # Use follow-up queries from gap analysis
        follow_ups = state.get("follow_up_queries", [])
        for query in follow_ups[:3]:
            retriever.retrieve(query)
    
    # Semantic search for most relevant chunks
    relevant = retriever.semantic_search(
        state["question"], 
        n_results=12
    )
    
    return {
        **state,
        "all_sources": retriever.all_sources,
        "relevant_chunks": relevant,
        "searched_queries": retriever.searched_queries,
    }

def reflect_node(state: ResearchState) -> ResearchState:
    """Node 3: Identify gaps, decide if more research needed"""
    console.print(Panel(
        "[bold magenta]REFLECTING[/bold magenta] - Checking gaps",
        border_style="magenta"
    ))
    
    planner = PlannerAgent()
    gap_result = planner.identify_gaps(
        question=state["question"],
        searched=state["searched_queries"],
        snippets=state["relevant_chunks"]
    )
    
    return {
        **state,
        "sufficient": gap_result.get("sufficient", True),
        "follow_up_queries": gap_result.get("follow_up_queries", []),
        "iteration": state["iteration"] + 1
    }

def verify_node(state: ResearchState) -> ResearchState:
    """Node 4: Fact-check the retrieved information"""
    console.print(Panel(
        "[bold red]VERIFYING[/bold red] - Fact checking",
        border_style="red"
    ))
    
    synthesizer = SynthesizerAgent()
    critic = CriticAgent()
    
    # Create findings summary from chunks
    findings = synthesizer.create_findings_summary(
        state["relevant_chunks"],
        state["question"]
    )
    
    # Verify findings
    verification = critic.verify(
        question=state["question"],
        findings=findings,
        sources=state["relevant_chunks"]
    )
    
    return {
        **state,
        "findings_summary": findings,
        "verification_result": verification
    }

def synthesize_node(state: ResearchState) -> ResearchState:
    """Node 5: Write the research report"""
    console.print(Panel(
        "[bold green]SYNTHESIZING[/bold green] - Writing report",
        border_style="green"
    ))
    
    synthesizer = SynthesizerAgent()
    critic = CriticAgent()
    
    # Write initial draft
    draft = synthesizer.draft(
        question=state["question"],
        verified_findings=state["findings_summary"],
        sources=state["relevant_chunks"]
    )
    
    # One refinement pass based on critic feedback
    feedback = critic.generate_feedback(
        draft=draft,
        verification=state["verification_result"]
    )
    
    if "good" not in feedback.lower():  # If there's real feedback
        final_report = synthesizer.refine(draft, feedback)
    else:
        final_report = draft
    
    # Save to file
    output_file = synthesizer.save_report(
        final_report, 
        state["question"]
    )
    
    return {
        **state,
        "draft": draft,
        "final_report": final_report,
        "output_file": output_file
    }

# ─────────────────────────────────────────────────
# Routing Logic
# ─────────────────────────────────────────────────

def should_continue_research(state: ResearchState) -> str:
    """
    After reflection: continue retrieval or move to verify?
    """
    if (not state["sufficient"] and 
        state["iteration"] < config.max_iterations):
        console.print(
            f"[yellow]→ More research needed "
            f"(iteration {state['iteration']})[/yellow]"
        )
        return "retrieve"
    else:
        console.print("[green]→ Sufficient info gathered[/green]")
        return "verify"

# ─────────────────────────────────────────────────
# Build the Graph
# ─────────────────────────────────────────────────

def build_research_graph() -> StateGraph:
    """Assemble the multi-agent workflow"""
    
    workflow = StateGraph(ResearchState)
    
    # Add nodes
    workflow.add_node("plan", plan_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("reflect", reflect_node)
    workflow.add_node("verify", verify_node)
    workflow.add_node("synthesize", synthesize_node)
    
    # Entry point
    workflow.set_entry_point("plan")
    
    # Linear edges
    workflow.add_edge("plan", "retrieve")
    workflow.add_edge("retrieve", "reflect")
    workflow.add_edge("verify", "synthesize")
    workflow.add_edge("synthesize", END)
    
    # Conditional: loop back or proceed
    workflow.add_conditional_edges(
        "reflect",
        should_continue_research,
        {
            "retrieve": "retrieve",  # Loop back
            "verify": "verify"       # Move forward
        }
    )
    
    return workflow.compile()

# ─────────────────────────────────────────────────
# Main Entry Point
# ─────────────────────────────────────────────────

def run_research(question: str) -> Dict:
    """Run the full research pipeline"""
    
    console.print(Panel(
        f"[bold white]AUTONOMOUS RESEARCH AGENT[/bold white]\n\n"
        f"Query: [italic]{question}[/italic]\n"
        f"Model: {config.planner_model} | "
        f"Max iterations: {config.max_iterations}",
        border_style="white",
        title="🔬 Starting Research"
    ))
    
    start_time = time.time()
    
    # Initialize graph
    graph = build_research_graph()
    
    # Initial state
    initial_state = ResearchState(
        question=question,
        sub_questions=[],
        research_angle="",
        all_sources=[],
        relevant_chunks=[],
        searched_queries=[],
        findings_summary="",
        verification_result={},
        draft="",
        final_report="",
        output_file="",
        iteration=0,
        sufficient=False,
        error=None,
        follow_up_queries=[]
    )
    
    # Run
    try:
        final_state = graph.invoke(initial_state)
        
        elapsed = time.time() - start_time
        
        console.print(Panel(
            f"[bold green]✅ RESEARCH COMPLETE[/bold green]\n\n"
            f"Time: {elapsed:.1f}s\n"
            f"Sources used: {len(final_state['all_sources'])}\n"
            f"Iterations: {final_state['iteration']}\n"
            f"Confidence: "
            f"{final_state['verification_result'].get('confidence_score', 0):.0%}\n"
            f"Output: {final_state['output_file']}",
            border_style="green"
        ))
        
        # Print report to console
        console.print("\n" + "="*60)
        console.print(final_state["final_report"])
        
        return final_state
        
    except Exception as e:
        console.print(f"[bold red]ERROR: {e}[/bold red]")
        raise

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Command line usage
        question = " ".join(sys.argv[1:])
    else:
        # Default test question
        question = (
            "What are the latest advances in "
            "transformer model efficiency techniques in 2024?"
        )
    
    result = run_research(question)
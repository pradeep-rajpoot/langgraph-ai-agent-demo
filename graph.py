from typing import Union, Tuple
from langgraph.graph import StateGraph, END
from agents import (
    AgentState, 
    SubjectDeterminer,
    QuestionAnalyzer, 
    ResponseGenerator, 
    ErrorHandler
)

def create_agent_graph() -> StateGraph:
    """Create and configure the agent workflow graph."""
    
    # Create the graph
    workflow = StateGraph(AgentState)
    
    # Add nodes for each agent
    workflow.add_node("determine_subject", SubjectDeterminer.determine_subject)
    workflow.add_node("analyze_question", QuestionAnalyzer.analyze)
    workflow.add_node("generate_response", ResponseGenerator.generate)
    workflow.add_node("handle_error", ErrorHandler.handle)
    
    def should_continue_after_subject(state: AgentState) -> Union[Tuple[bool, str], bool]:
        """Determine if we should continue based on the subject."""
        if state["subject"] not in SubjectDeterminer.ALLOWED_SUBJECTS:
            return True  # This will route to handle_error
        return False
    
    def should_continue_after_response(state: AgentState) -> Union[Tuple[bool, str], bool]:
        """Determine if we should continue after response generation."""
        if "error" in state["response"].lower():
            return True
        return False
    
    # Configure the workflow
    workflow.set_entry_point("determine_subject")
    
    # Add edges with conditions
    workflow.add_conditional_edges(
        "determine_subject",
        should_continue_after_subject,
        {
            True: "handle_error",
            False: "analyze_question"
        }
    )
    
    workflow.add_edge("analyze_question", "generate_response")
    
    workflow.add_conditional_edges(
        "generate_response",
        should_continue_after_response,
        {
            True: "handle_error",
            False: END
        }
    )
    
    workflow.add_edge("handle_error", END)
    
    return workflow.compile() 
"""
Graph RAG Implementation using FalkorDB + Ollama (Llama 3) + LangGraph.

Tech Stack:
- FalkorDB: Graph database for storing knowledge (entities and relationships)
- Ollama (Llama 3): Local LLM for reasoning and Cypher query generation
- LangGraph: Orchestrates the reasoning loop and agent workflow

Architecture:
1. User asks a question
2. LangGraph agent decides if graph query is needed
3. If needed, LLM generates Cypher query for FalkorDB
4. Results are retrieved from graph
5. LLM formulates final answer using graph data + original question

Example:
    >>> from aivault.generative_ai.large_language_models.rag.graph_rag import GraphRAG
    >>> 
    >>> # Initialize with FalkorDB and Ollama
    >>> rag = GraphRAG(
    ...     graph_name="company_knowledge",
    ...     falkordb_host="localhost",
    ...     falkordb_port=6379,
    ...     ollama_model="llama3"
    ... )
    >>> 
    >>> # Add knowledge to graph
    >>> rag.add_knowledge(
    ...     "Nvidia partners with TSMC for chip manufacturing"
    ... )
    >>> 
    >>> # Query with multi-hop reasoning
    >>> answer = rag.query("Who does Nvidia work with?")
"""

import logging
from typing import List, Dict, Any, Optional, Union, Literal, Annotated
from dataclasses import dataclass
from pathlib import Path
import os
import re

# Optional imports with graceful fallback
try:
    from falkordb import FalkorDB
except ImportError:
    FalkorDB = None

try:
    from langchain_community.llms import Ollama
    from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
    from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
except ImportError:
    Ollama = None
    BaseMessage = HumanMessage = AIMessage = SystemMessage = None
    ChatPromptTemplate = PromptTemplate = None

from typing import TypedDict

try:
    from langgraph.graph import StateGraph, END
except ImportError:
    StateGraph = END = None

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# LangGraph State Definition
class GraphRAGState(TypedDict):
    """State for the Graph RAG agent workflow."""
    question: str
    needs_graph_query: bool
    cypher_query: Optional[str]
    graph_results: Optional[List[Dict[str, Any]]]
    final_answer: str
    reasoning_steps: List[str]


@dataclass
class GraphRAGConfig:
    """Configuration for Graph RAG system."""
    
    # FalkorDB settings
    graph_name: str = "knowledge_graph"
    falkordb_host: str = "localhost"
    falkordb_port: int = 6379
    falkordb_username: Optional[str] = None
    falkordb_password: Optional[str] = None
    
    # Ollama settings
    ollama_model: str = "llama3"
    ollama_base_url: str = "http://localhost:11434"
    ollama_temperature: float = 0.0
    
    # Processing settings
    max_retries: int = 3
    verbose: bool = True


class GraphRAG:
    """
    Graph RAG system using FalkorDB, Ollama (Llama 3), and LangGraph.
    
    This implementation follows the agentic RAG pattern:
    1. Decide if graph query is needed
    2. Generate Cypher query using LLM
    3. Execute query against FalkorDB
    4. Synthesize final answer using graph results
    
    Example:
        >>> rag = GraphRAG(graph_name="tech_companies")
        >>> rag.add_knowledge("Nvidia partners with TSMC")
        >>> rag.add_knowledge("TSMC manufactures chips in Taiwan")
        >>> answer = rag.query("Where does Nvidia's partner manufacture chips?")
    """
    
    def __init__(
        self,
        graph_name: str = "knowledge_graph",
        falkordb_host: str = "localhost",
        falkordb_port: int = 6379,
        ollama_model: str = "llama3",
        ollama_base_url: str = "http://localhost:11434",
        verbose: bool = True
    ):
        """
        Initialize Graph RAG system.
        
        Args:
            graph_name: Name of the FalkorDB graph
            falkordb_host: FalkorDB host address
            falkordb_port: FalkorDB port
            ollama_model: Ollama model name (default: llama3)
            ollama_base_url: Ollama server URL
            verbose: Enable verbose logging
        """
        self.config = GraphRAGConfig(
            graph_name=graph_name,
            falkordb_host=falkordb_host,
            falkordb_port=falkordb_port,
            ollama_model=ollama_model,
            ollama_base_url=ollama_base_url,
            verbose=verbose
        )
        
        # Initialize FalkorDB
        self._init_falkordb()
        
        # Initialize Ollama LLM
        self._init_ollama()
        
        # Initialize LangGraph workflow
        self._init_langgraph()
        
        logger.info(f"✅ Graph RAG initialized with graph '{graph_name}' and model '{ollama_model}'")
    
    def _init_falkordb(self) -> None:
        """Initialize FalkorDB connection."""
        if FalkorDB is None:
            raise ImportError("FalkorDB is required. Install with: pip install falkordb")
        
        try:
            self.falkordb = FalkorDB(
                host=self.config.falkordb_host,
                port=self.config.falkordb_port,
                username=self.config.falkordb_username,
                password=self.config.falkordb_password
            )
            self.graph = self.falkordb.select_graph(self.config.graph_name)
            logger.info(f"✅ Connected to FalkorDB at {self.config.falkordb_host}:{self.config.falkordb_port}")
        except Exception as e:
            logger.error(f"❌ Failed to connect to FalkorDB: {e}")
            raise
    
    def _init_ollama(self) -> None:
        """Initialize Ollama LLM."""
        if Ollama is None:
            raise ImportError("LangChain is required. Install with: pip install langchain langchain-community")
        
        try:
            self.llm = Ollama(
                model=self.config.ollama_model,
                base_url=self.config.ollama_base_url,
                temperature=self.config.ollama_temperature
            )
            # Test connection
            response = self.llm.invoke("Test")
            logger.info(f"✅ Connected to Ollama model '{self.config.ollama_model}'")
        except Exception as e:
            logger.error(f"❌ Failed to connect to Ollama: {e}")
            logger.info("Make sure Ollama is running: ollama serve")
            raise
    
    def _init_langgraph(self) -> None:
        """Initialize LangGraph workflow."""
        if StateGraph is None:
            raise ImportError("LangGraph is required. Install with: pip install langgraph")
        
        # Create the workflow graph
        workflow = StateGraph(GraphRAGState)
        
        # Add nodes for each step
        workflow.add_node("decide_query", self._decide_if_graph_needed)
        workflow.add_node("generate_cypher", self._generate_cypher_query)
        workflow.add_node("execute_query", self._execute_graph_query)
        workflow.add_node("synthesize_answer", self._synthesize_final_answer)
        
        # Define edges (workflow flow)
        workflow.set_entry_point("decide_query")
        
        # Conditional edge: only query graph if needed
        workflow.add_conditional_edges(
            "decide_query",
            self._should_query_graph,
            {
                "query": "generate_cypher",
                "skip": "synthesize_answer"
            }
        )
        
        workflow.add_edge("generate_cypher", "execute_query")
        workflow.add_edge("execute_query", "synthesize_answer")
        workflow.add_edge("synthesize_answer", END)
        
        # Compile the workflow
        self.workflow = workflow.compile()
        logger.info("✅ LangGraph workflow initialized")
    
    def add_knowledge(
        self,
        statement: str,
        extract_entities: bool = True
    ) -> Dict[str, Any]:
        """
        Add knowledge to the graph.
        
        The LLM will parse the statement and create appropriate nodes and relationships.
        
        Args:
            statement: Knowledge statement (e.g., "Nvidia partners with TSMC")
            extract_entities: Whether to extract entities automatically
            
        Returns:
            Dictionary with created nodes and relationships
        """
        logger.info(f"Adding knowledge: {statement}")
        
        # Use LLM to extract entities and relationships
        extraction_prompt = f"""Extract entities and relationships from this statement and return ONLY a valid Cypher CREATE query.

Statement: {statement}

Example:
Statement: "Nvidia partners with TSMC"
Output: CREATE (n:Company {{name: 'Nvidia'}})-[r:PARTNERS_WITH]->(t:Company {{name: 'TSMC'}})

Important: Return ONLY the Cypher query, no explanations or numbered lists.

Cypher query:"""
        
        cypher_query = self.llm.invoke(extraction_prompt)
        
        # Clean up the response to extract just the Cypher query
        cypher_query = self._extract_cypher(cypher_query)
        
        if self.config.verbose:
            logger.info(f"Generated Cypher: {cypher_query}")
        
        # Execute the query
        try:
            result = self.graph.query(cypher_query)
            logger.info(f"✅ Knowledge added successfully")
            return {
                "cypher": cypher_query,
                "result": result
            }
        except Exception as e:
            logger.error(f"❌ Failed to add knowledge: {e}")
            raise
    
    def query(self, question: str) -> str:
        """
        Query the knowledge graph using natural language.
        
        This uses the LangGraph workflow:
        1. Decide if graph query is needed
        2. Generate Cypher query
        3. Execute against FalkorDB
        4. Synthesize final answer
        
        Args:
            question: Natural language question
            
        Returns:
            Final answer as string
        """
        logger.info(f"Query: {question}")
        
        # Initialize state
        initial_state: GraphRAGState = {
            "question": question,
            "needs_graph_query": False,
            "cypher_query": None,
            "graph_results": None,
            "final_answer": "",
            "reasoning_steps": []
        }
        
        # Execute workflow
        final_state = self.workflow.invoke(initial_state)
        
        if self.config.verbose:
            logger.info(f"Reasoning steps:")
            for step in final_state["reasoning_steps"]:
                logger.info(f"  - {step}")
        
        return final_state["final_answer"]
    
    # LangGraph Node Functions
    
    def _decide_if_graph_needed(self, state: GraphRAGState) -> GraphRAGState:
        """Step 1: Decide if we need to query the graph."""
        question = state["question"]
        
        prompt = f"""You are a helpful assistant with access to a knowledge graph.

Question: {question}

Do you need to query the knowledge graph to answer this question? 
- Answer "YES" if the question asks about specific entities, relationships, or facts that would be in a knowledge graph
- Answer "NO" if it's a general question that doesn't require graph data

Answer (YES or NO):"""
        
        response = self.llm.invoke(prompt).strip().upper()
        needs_query = "YES" in response
        
        state["needs_graph_query"] = needs_query
        state["reasoning_steps"].append(
            f"Decision: {'Need' if needs_query else 'No need for'} graph query"
        )
        
        logger.info(f"Graph query needed: {needs_query}")
        return state
    
    def _should_query_graph(self, state: GraphRAGState) -> Literal["query", "skip"]:
        """Routing function for conditional edge."""
        return "query" if state["needs_graph_query"] else "skip"
    
    def _generate_cypher_query(self, state: GraphRAGState) -> GraphRAGState:
        """Step 2: Generate Cypher query using LLM."""
        question = state["question"]
        
        # Get graph schema for context
        schema_info = self._get_graph_schema()
        
        prompt = f"""Generate a Cypher query to answer the question. Return ONLY the query.

Graph Schema:
{schema_info}

Question: {question}

Example:
Question: "Who does Nvidia partner with?"
Output: MATCH (n:Company {{name: 'Nvidia'}})-[r:PARTNERS_WITH]->(p) RETURN p.name

Important: Return ONLY the Cypher MATCH query, no explanations.

Cypher query:"""
        
        cypher_query = self.llm.invoke(prompt)
        cypher_query = self._extract_cypher(cypher_query)
        
        state["cypher_query"] = cypher_query
        state["reasoning_steps"].append(f"Generated Cypher: {cypher_query}")
        
        logger.info(f"Generated Cypher query: {cypher_query}")
        return state
    
    def _execute_graph_query(self, state: GraphRAGState) -> GraphRAGState:
        """Step 3: Execute Cypher query against FalkorDB."""
        cypher_query = state["cypher_query"]
        
        try:
            result = self.graph.query(cypher_query)
            state["graph_results"] = result.result_set if hasattr(result, 'result_set') else []
            state["reasoning_steps"].append(f"Retrieved {len(state['graph_results'])} results from graph")
            logger.info(f"Query executed: {len(state['graph_results'])} results")
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            state["graph_results"] = []
            state["reasoning_steps"].append(f"Query failed: {e}")
        
        return state
    
    def _synthesize_final_answer(self, state: GraphRAGState) -> GraphRAGState:
        """Step 4: Synthesize final answer using graph data and original question."""
        question = state["question"]
        graph_results = state.get("graph_results", [])
        
        if graph_results:
            # Format graph results for LLM
            results_text = "\n".join([str(result) for result in graph_results[:10]])  # Limit to 10 results
            
            prompt = f"""Answer the question using the information from the knowledge graph.

Question: {question}

Knowledge Graph Results:
{results_text}

Provide a clear, concise answer based on the graph data:"""
        else:
            prompt = f"""Answer the following question to the best of your ability:

Question: {question}

Answer:"""
        
        answer = self.llm.invoke(prompt)
        state["final_answer"] = answer.strip()
        state["reasoning_steps"].append("Synthesized final answer")
        
        logger.info(f"Final answer generated")
        return state
    
    # Helper Methods
    
    def _extract_cypher(self, text: str) -> str:
        """Extract Cypher query from LLM response."""
        # Remove markdown code blocks
        text = re.sub(r'```cypher\n?', '', text)
        text = re.sub(r'```\n?', '', text)
        
        # Try to find a line that starts with Cypher keywords
        lines = text.strip().split('\n')
        cypher_lines = []
        
        for line in lines:
            line = line.strip()
            # Only include lines that START with Cypher keywords (case insensitive)
            # Stop if we hit numbered lists or explanatory text
            if line and line[0].isdigit():
                break
            if line.upper().startswith(('CREATE', 'MATCH', 'RETURN', 'WHERE', 'MERGE', 'WITH', 'OPTIONAL')):
                cypher_lines.append(line)
            elif cypher_lines:  # If we've started collecting Cypher, stop at non-Cypher lines
                break
        
        result = ' '.join(cypher_lines) if cypher_lines else text.strip().split('\n')[0]
        
        # Remove any trailing explanation text after the query
        # Look for common patterns that indicate explanation text
        for pattern in [r'\s+1\.', r'\s+Note:', r'\s+Explanation:', r'\s+This query']:
            result = re.split(pattern, result, maxsplit=1)[0]
        
        return result.strip()
    
    def _get_graph_schema(self) -> str:
        """Get a summary of the graph schema."""
        try:
            # Get node labels
            labels_query = "CALL db.labels()"
            labels_result = self.graph.query(labels_query)
            labels = [row[0] for row in labels_result.result_set] if hasattr(labels_result, 'result_set') else []
            
            # Get relationship types
            rels_query = "CALL db.relationshipTypes()"
            rels_result = self.graph.query(rels_query)
            rel_types = [row[0] for row in rels_result.result_set] if hasattr(rels_result, 'result_set') else []
            
            schema = f"Node Labels: {', '.join(labels)}\nRelationship Types: {', '.join(rel_types)}"
            return schema
        except Exception as e:
            logger.warning(f"Could not retrieve schema: {e}")
            return "Schema information unavailable"
    
    def get_graph_stats(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph."""
        try:
            # Count nodes
            nodes_result = self.graph.query("MATCH (n) RETURN count(n) as count")
            node_count = nodes_result.result_set[0][0] if nodes_result.result_set else 0
            
            # Count relationships
            rels_result = self.graph.query("MATCH ()-[r]->() RETURN count(r) as count")
            rel_count = rels_result.result_set[0][0] if rels_result.result_set else 0
            
            return {
                "graph_name": self.config.graph_name,
                "nodes": node_count,
                "relationships": rel_count,
                "schema": self._get_graph_schema()
            }
        except Exception as e:
            logger.error(f"Failed to get graph stats: {e}")
            return {"error": str(e)}
    
    def visualize_workflow(self) -> None:
        """Print a visualization of the LangGraph workflow."""
        print("\n" + "="*60)
        print("Graph RAG Workflow (LangGraph)")
        print("="*60)
        print("""
        ┌─────────────────┐
        │  User Question  │
        └────────┬────────┘
                 │
                 ▼
        ┌─────────────────┐
        │ Decide if Graph │  ◄── LLM decides
        │  Query Needed   │
        └────────┬────────┘
                 │
          ┌──────┴──────┐
          │             │
    [YES] │             │ [NO]
          │             │
          ▼             ▼
 ┌──────────────┐   ┌──────────────┐
 │  Generate    │   │  Direct      │
 │  Cypher      │   │  Answer      │
 │  Query       │   └──────┬───────┘
 └──────┬───────┘          │
        │                  │
        ▼                  │
 ┌──────────────┐          │
 │  Execute     │          │
 │  Query on    │          │
 │  FalkorDB    │          │
 └──────┬───────┘          │
        │                  │
        └──────┬───────────┘
               │
               ▼
        ┌──────────────┐
        │  Synthesize  │  ◄── LLM formulates answer
        │  Final       │      using graph data
        │  Answer      │
        └──────┬───────┘
               │
               ▼
        ┌──────────────┐
        │    Return    │
        │    Answer    │
        └──────────────┘
        """)
        print("="*60 + "\n")


# Convenience function for quick setup
def create_graph_rag(
    graph_name: str = "knowledge_graph",
    **kwargs
) -> GraphRAG:
    """
    Create a Graph RAG instance with default settings.
    
    Args:
        graph_name: Name for the knowledge graph
        **kwargs: Additional configuration options
        
    Returns:
        Configured GraphRAG instance
        
    Example:
        >>> rag = create_graph_rag("tech_companies")
        >>> rag.add_knowledge("Nvidia partners with TSMC")
        >>> answer = rag.query("Who does Nvidia partner with?")
    """
    return GraphRAG(graph_name=graph_name, **kwargs)


# Example usage
if __name__ == "__main__":
    print(__doc__)
    
    print("\n" + "="*60)
    print("Graph RAG Example Setup")
    print("="*60)
    print("\nPrerequisites:")
    print("1. Install dependencies:")
    print("   pip install falkordb langchain langchain-community langgraph")
    print("\n2. Start FalkorDB:")
    print("   docker run -p 6379:6379 -it --rm falkordb/falkordb")
    print("\n3. Start Ollama:")
    print("   ollama serve")
    print("   ollama pull llama3")
    print("\n4. Run example:")
    print("   python graph_rag.py")
    print("="*60)
    
    # Uncomment to run example:
    try:
        # Create Graph RAG instance
        rag = create_graph_rag("tech_demo")
        
        # Show workflow
        rag.visualize_workflow()
        
        # Add some knowledge
        rag.add_knowledge("Nvidia partners with TSMC for chip manufacturing")
        rag.add_knowledge("TSMC is located in Taiwan")
        rag.add_knowledge("Nvidia develops AI chips and GPUs")
        
        # Query with multi-hop reasoning
        questions = [
            "Who does Nvidia partner with?",
            "Where is Nvidia's partner located?",  # Requires: Nvidia → TSMC → Taiwan
            "What does Nvidia develop?"
        ]
        
        for question in questions:
            print(f"\n❓ {question}")
            answer = rag.query(question)
            print(f"💡 {answer}")
        
        # Show graph stats
        print("\n" + "="*60)
        stats = rag.get_graph_stats()
        print("Graph Statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure FalkorDB and Ollama are running!")

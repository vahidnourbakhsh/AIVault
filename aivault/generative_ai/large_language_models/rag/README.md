# Graph RAG: FalkorDB + Ollama + LangGraph 🕸️

Agentic Graph RAG implementation using the following tech stack.

## 🏗️ Tech Stack

| Component | Purpose |
|-----------|---------|
| **FalkorDB** | Graph database storing knowledge: `(Nvidia)—[PARTNERS_WITH]—>(TSMC)` |
| **Ollama (Llama 3)** | Local LLM for reasoning and Cypher generation |
| **LangGraph** | Orchestrates the agentic workflow loop |

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install falkordb langchain langchain-community langgraph
```

### 2. Start Services

```bash
# Start FalkorDB (Docker)
docker run -p 6379:6379 -it --rm falkordb/falkordb

# Start Ollama
ollama serve
ollama pull llama3
```

### 3. Use Graph RAG

```python
from aivault.generative_ai.large_language_models.rag.graph_rag import GraphRAG

# Initialize
rag = GraphRAG(
    graph_name="tech_knowledge",
    ollama_model="llama3"
)

# Add knowledge
rag.add_knowledge("Nvidia partners with TSMC for chip manufacturing")
rag.add_knowledge("TSMC is located in Taiwan")

# Query with multi-hop reasoning
answer = rag.query("Where is Nvidia's partner located?")
# Multi-hop: Nvidia → TSMC → Taiwan
print(answer)
```

## 🔄 How The Loop Works

LangGraph manages this workflow:

```
┌─────────────────┐
│  User Question  │  Step A: User asks a question
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ LLM Decides:    │  Step B: "Do I need to check the graph?"
│ Query graph?    │
└────────┬────────┘
         │
   ┌─────┴─────┐
   │           │
[YES]         [NO]
   │           │
   ▼           ▼
┌──────────┐  ┌──────────┐
│Generate  │  │ Direct   │
│Cypher    │  │ Answer   │
└────┬─────┘  └────┬─────┘
     │             │
     ▼             │
┌──────────┐       │
│ Query    │       │
│FalkorDB  │  Step C: Query the graph if needed
└────┬─────┘       │
     │             │
     └──────┬──────┘
            │
            ▼
     ┌──────────┐
     │Synthesize│  Step D: Format final answer
     │ Answer   │       using graph data + question
     └──────────┘
```

Visualize in code:

```python
rag.visualize_workflow()
```

## 📝 Examples

### Adding Knowledge

```python
# Single statements
rag.add_knowledge("Nvidia partners with TSMC")
rag.add_knowledge("TSMC manufactures in Taiwan")
rag.add_knowledge("Taiwan is in Asia")

# The LLM automatically extracts entities and relationships
# Creates: (Nvidia)-[PARTNERS_WITH]->(TSMC)
#          (TSMC)-[LOCATED_IN]->(Taiwan)
#          (Taiwan)-[PART_OF]->(Asia)
```

### Querying

```python
# Simple queries
answer = rag.query("Who does Nvidia partner with?")

# Multi-hop reasoning
answer = rag.query("What continent is Nvidia's partner's location in?")
# Reasoning path: Nvidia → TSMC → Taiwan → Asia

# Check reasoning steps
rag.config.verbose = True  # Enable to see reasoning
```

### Graph Stats

```python
stats = rag.get_graph_stats()
print(f"Nodes: {stats['nodes']}")
print(f"Relationships: {stats['relationships']}")
print(f"Schema: {stats['schema']}")
```

## 🎯 When to Use Graph RAG

✅ **Use Graph RAG when:**

- Questions require multi-hop reasoning
- Relationships between entities matter
- You need explainable reasoning paths
- Knowledge is structured (org charts, tech stacks, etc.)

❌ **Use Vector RAG instead when:**

- Simple semantic search is sufficient
- Documents are unstructured prose
- Speed is critical and relationships don't matter

## 🔧 Advanced Configuration

```python
from aivault.generative_ai.large_language_models.rag.graph_rag import GraphRAGConfig, GraphRAG

config = GraphRAGConfig(
    graph_name="my_graph",
    falkordb_host="localhost",
    falkordb_port=6379,
    ollama_model="llama3",
    ollama_base_url="http://localhost:11434",
    ollama_temperature=0.0,
    verbose=True
)

rag = GraphRAG(**config.__dict__)
```

## 🧪 Example Notebooks

See [`examples/graph_rag_showcase.ipynb`](../../../../examples/graph_rag_showcase.ipynb) for:

- Complete setup walkthrough
- Real-world use cases
- Multi-hop reasoning examples
- Performance tips

## 🐛 Troubleshooting

### FalkorDB Not Connecting

```bash
# Check if FalkorDB is running
docker ps | grep falkordb

# Restart if needed
docker run -p 6379:6379 -it --rm falkordb/falkordb
```

### Ollama Not Working

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Start if needed
ollama serve
ollama pull llama3
```

### Import Errors

```bash
# Reinstall dependencies
pip install --upgrade falkordb langchain langchain-community langgraph
```

## 📚 Further Reading

- [FalkorDB Documentation](https://docs.falkordb.com/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [Ollama Documentation](https://ollama.ai/)
- [Cypher Query Language](https://neo4j.com/docs/cypher-manual/current/)

## 🤝 Contributing

To extend this implementation:

1. Add new node types in FalkorDB
2. Improve Cypher query generation
3. Add query result caching
4. Implement graph visualization
5. Add unit tests

## 📄 License

Part of the AIVault project - see main repository LICENSE.

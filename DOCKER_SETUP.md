# Docker Setup Guide for AIVault

## Summary
This project uses **Colima** instead of Docker Desktop for running Docker containers. Colima is a lightweight, open-source container runtime that doesn't require admin privileges.

## What Was Installed
- **Colima**: Lightweight Docker runtime for macOS
- **Lima**: Linux virtual machine manager (dependency of Colima)
- **FalkorDB**: Graph database running in Docker for Graph RAG

## Quick Commands

### Start/Stop Colima
```bash
# Start Colima (if not already running)
colima start

# Stop Colima
colima stop

# Check Colima status
colima status

# Restart Colima
colima restart
```

### Docker Commands
```bash
# List running containers
docker ps

# List all containers (including stopped)
docker ps -a

# Stop a container
docker stop <container_name>

# Remove a container
docker rm <container_name>

# View container logs
docker logs <container_name>
```

### FalkorDB Specific Commands
```bash
# Start FalkorDB (if not already running)
docker start falkordb

# Stop FalkorDB
docker stop falkordb

# Remove FalkorDB container (if you need to recreate it)
docker rm falkordb

# Create a new FalkorDB container (if removed)
docker run --name falkordb -p 6379:6379 -d falkordb/falkordb:latest

# View FalkorDB logs
docker logs falkordb
```

## Startup Instructions

### After Reboot
When you restart your Mac, you'll need to start Colima again:

```bash
# Start Colima
colima start

# Verify Docker is working
docker ps

# Start FalkorDB if it's not running
docker start falkordb
```

### First Time Setup (Already Completed)
✅ Colima installed via Homebrew
✅ Colima started and configured
✅ FalkorDB container created and running on port 6379

## Troubleshooting

### "Cannot connect to the Docker daemon" Error
This means Colima is not running. Solution:
```bash
colima start
```

### FalkorDB Container Not Running
```bash
# Check if container exists
docker ps -a | grep falkordb

# If it exists but is stopped, start it
docker start falkordb

# If it doesn't exist, create it
docker run --name falkordb -p 6379:6379 -d falkordb/falkordb:latest
```

### Port 6379 Already in Use
```bash
# Find what's using the port
lsof -i :6379

# Stop the conflicting service or use a different port
docker run --name falkordb -p 6380:6379 -d falkordb/falkordb:latest
```

### Reset Everything
```bash
# Stop all containers
docker stop $(docker ps -aq)

# Remove all containers
docker rm $(docker ps -aq)

# Stop Colima
colima stop

# Delete Colima VM (clean slate)
colima delete

# Start fresh
colima start
docker run --name falkordb -p 6379:6379 -d falkordb/falkordb:latest
```

## Why Colima Instead of Docker Desktop?

1. **No Admin Rights Required**: Docker Desktop installation failed due to lack of admin privileges
2. **Lightweight**: Uses fewer resources than Docker Desktop
3. **Open Source**: Fully open-source alternative
4. **Perfect for Development**: Ideal for local development and testing
5. **Compatible**: Works with all standard Docker commands and tools

## Integration with Graph RAG

Your Graph RAG implementation automatically connects to FalkorDB at `localhost:6379`. Make sure:

1. ✅ Colima is running (`colima status`)
2. ✅ FalkorDB container is running (`docker ps | grep falkordb`)
3. ✅ Port 6379 is accessible

Then run your Graph RAG code:
```python
from aivault.generative_ai.large_language_models.rag.graph_rag import GraphRAG

# Initialize Graph RAG (connects to FalkorDB automatically)
rag = GraphRAG(
    graph_name="my_knowledge_graph",
    falkordb_host="localhost",
    falkordb_port=6379,
    ollama_model="llama3"
)
```

## Useful Resources
- [Colima Documentation](https://github.com/abiosoft/colima)
- [FalkorDB Documentation](https://docs.falkordb.com/)
- [AIVault Graph RAG README](./aivault/generative_ai/large_language_models/rag/README.md)

## Auto-Start Colima on Login (Optional)

To automatically start Colima when you log in:
```bash
brew services start colima
```

To disable auto-start:
```bash
brew services stop colima
```

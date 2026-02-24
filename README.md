# Deep Agent Demo

A small continuous terminal chat agent that:

- Generates a short step-by-step plan for a user question
- Uses Tavily for web search snippets (if available)
- Produces concise step outputs and a final short answer

Quick start

1. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

3. Add your environment variables in `.env` (at minimum):

```
TAVILY_API_KEY=your_tavily_key
AZURE_OPENAI_API_KEY=your_azure_key
AZURE_OPENAI_ENDPOINT=https://your-azure-endpoint/
AZURE_OPENAI_DEPLOYMENT=gpt-4.1
AZURE_OPENAI_API_VERSION= "version"
```

4. Run the agent:

```powershell
& "C:/Users/SivakumarBetterLives/OneDrive - Better Lives/Desktop/deep agent demo/venv/Scripts/python.exe" .\deep_agent.py
```

Notes

- If Tavily is unavailable or the API key is invalid, the agent will fall back to LLM-only concise answers.
- `memory.json` stores recent conversation outputs.

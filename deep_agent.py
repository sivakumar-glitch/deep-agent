from langchain_openai import AzureChatOpenAI
from dotenv import load_dotenv
import json
import os
from tavily import TavilyClient

#------------------
# load model
#-----------------

load_dotenv()
llm = None


def load_model():
    global llm
    if llm is not None:
        return llm

    print("loading model...")
    required = ["AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"]
    missing = [item for item in required if not os.getenv(item)]
    if missing:
        missing_text = ", ".join(missing)
        raise RuntimeError(
            f"Missing environment variables: {missing_text}. "
            "Set them in your .env file before running the script."
        )

    llm = AzureChatOpenAI(
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
        temperature=0
    )

    print("model loaded successfully.\n")
    return llm

#------------------
#planning tool 
#------------------

def create_plan(goal):
    model = load_model()
    prompt = f"""
You are a professional curriculum designer.

Create exactly 5 clear, practical learning steps for:


GOAL: {goal}

Rules:
- Create exactly 5 clear steps.
- Each step must begin with "Step X:".
- Each step must be specific and actionable.
- Each step should build logically on the previous one.
- Each step must be on a new line.
- Do NOT repeat the goal.
- Keep steps short but meaningful.

Generate the 5 steps in below format:

Step 1:
Step 2:
Step 3:
Step 4:
Step 5:

"""
    response = model.invoke(prompt)
    return response.content.strip()


def web_search(query, num_results=5):
    results = []
    error_message = None
    try:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise RuntimeError("Missing TAVILY_API_KEY in .env")

        client = TavilyClient(api_key=api_key)
        response = client.search(query, max_results=num_results, include_answer=False)
        for item in response.get("results", []):
            results.append(
                {
                    "title": item.get("title", ""),
                    "snippet": item.get("content", ""),
                    "url": item.get("url", "")
                }
            )
        if not results:
            error_message = "No search results returned"
    except Exception as error:
        error_message = str(error)

    return results, error_message

# ----------------------------
# Sub Agent
# ----------------------------


def writing_agent(task, goal):
    model = load_model()
    sources, search_error = web_search(f"{goal} {task}")
    if search_error:
        # Detect common auth/errors and provide clear guidance
        low = search_error.lower()
        if "unauthorized" in low or "invalid api key" in low or "invalid" in low:
            return (
                "Search failed: Unauthorized or invalid TAVILY_API_KEY.\n"
                "• Check `TAVILY_API_KEY` in your .env file.\n"
                "• For PowerShell: set in .env or run `setx TAVILY_API_KEY \"your_key\"` then restart shell.\n"
                "• For Bash: `export TAVILY_API_KEY=your_key` and re-run script.\n"
                "• If you don't have a key, get one from Tavily dashboard."
            )
        if "missing tavily_apikey" in low or "missing tavily_api_key" in low or "missing tavily" in low:
            return (
                "Search failed: Missing TAVILY_API_KEY in .env.\n"
                "Add a line to .env: TAVILY_API_KEY=your_key\n"
                "Then restart the script."
            )
        return f"Search failed: {search_error}"
    if sources:
        sources_text = "\n".join(
            [
                f"- {item['title']}: {item['snippet']} ({item['url']})"
                for item in sources
            ]
        )
    else:
        sources_text = "- No sources found"

    prompt = f"""
You are a concise assistant.

Your job:
- Use ONLY facts from SEARCH RESULTS
- If sources are missing/unclear, say "Not enough verified sources"
- Maximum 30 words total
- Use 1-2 bullet points only
- Be direct and actionable
- No fluff or explanations

GOAL:
{goal}

TASK:
{task}

SEARCH RESULTS:
{sources_text}
"""
    response = model.invoke(prompt)
    return response.content.strip()


def writing_agent_without_search(task, goal):
    model = load_model()
    prompt = f"""
You are a concise assistant.

Your job:
- Answer directly without web search
- Maximum 30 words total
- Use 1-2 bullet points only
- Be direct and actionable
- If uncertain, say "Not enough verified sources"

GOAL:
{goal}

TASK:
{task}
"""
    response = model.invoke(prompt)
    return response.content.strip()

# ----------------------------
# Memory System
# ----------------------------

def save_memory(filename, data):
    with open(filename, "w") as f:
        json.dump(data, f, indent=2)


# ----------------------------
# Deep Agent Orchestrator
# ----------------------------

def deep_agent(goal):
    print("Goal:", goal)

    # Step 1: Create Plan
    plan = create_plan(goal)
    print("\nGenerated Plan:\n", plan)

    steps = [line.strip() for line in plan.split("\n") if line.strip().lower().startswith("step")]
    results = []
    search_disabled_for_this_goal = False

    # Step 2: Execute Steps
    print("\nSub Agent output\n")
    for step in steps:
        if search_disabled_for_this_goal:
            result = writing_agent_without_search(step, goal)
        else:
            result = writing_agent(step, goal)
            if result.startswith("Search failed: Unauthorized or invalid TAVILY_API_KEY") or result.startswith("Search failed: Missing TAVILY_API_KEY"):
                print("Search is unavailable for this question. Continuing without web search.")
                search_disabled_for_this_goal = True
                result = writing_agent_without_search(step, goal)

        print("Completed:", result)
        results.append(result)

    # Step 3: Save Memory
    summary_prompt = f"""
User question:
{goal}

Combine these notes into ONE SHORT final answer.
- Use ONLY facts stated in NOTES
- If notes are weak or conflicting, say "Not enough verified sources"
- Maximum 3-5 bullet points
- Each bullet: 10 words or less
- Direct answers only - no explanations

NOTES:
{chr(10).join(results)}
"""
    final_answer = load_model().invoke(summary_prompt).content.strip()

    memory_payload = {
        "goal": goal,
        "plan": steps,
        "step_outputs": results,
        "final_answer": final_answer
    }

    save_memory("memory.json", memory_payload)

    print("\nFinal Answer:\n")
    print(final_answer)
    print("\nAll tasks completed. Memory saved to memory.json")

    return final_answer

# ----------------------------
# Run the Agent
# ----------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Deep Agent Chat - Continuous Mode")
    print("=" * 60)
    print("Ask me anything! Type 'exit', 'quit', or 'bye' to stop.\n")
    
    while True:
        user_goal = input("\n💬 You: ").strip()
        
        if not user_goal:
            print("⚠️  Please enter a valid question.")
            continue
            
        if user_goal.lower() in ["exit", "quit", "bye", "stop"]:
            print("\n👋 Goodbye! Chat session ended.")
            break
            
        print("\n🤖 Bot: Processing your question...\n")
        deep_agent(user_goal)
        print("\n" + "=" * 60)

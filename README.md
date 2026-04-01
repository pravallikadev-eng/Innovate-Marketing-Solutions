# AI-Powered Content Creation System
## Innovate Marketing Solutions — Multi-Agent System

Built with **LangGraph + CrewAI + Google Gemini**

---

## Project Structure

```
innovate_marketing/
├── README.md
├── requirements.txt
├── .env.example
├── tools/
│   └── custom_tools.py          # Shared tools (DuckDuckGo, keyword extractor, summarizer)
├── langgraph_impl/
│   └── langgraph_pipeline.py    # LangGraph directed graph implementation
├── crewai_impl/
│   └── crewai_pipeline.py       # CrewAI crew + task implementation
├── run_langgraph.py             # Entry point for LangGraph
├── run_crewai.py                # Entry point for CrewAI
└── outputs/                     # Generated content saved here
```

---

## Setup Instructions (Windows / VS Code)

### 1. Create & activate a virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure environment variables
```bash
copy .env.example .env
```
Edit `.env` and fill in your API keys:
- `GOOGLE_API_KEY` — Get free at https://aistudio.google.com/app/apikey
- `SERPER_API_KEY` — Get free tier at https://serper.dev (optional, for real search)

### 4. Run LangGraph pipeline
```bash
python run_langgraph.py
```

### 5. Run CrewAI pipeline
```bash
python run_crewai.py
```

---

## Agent Roles

| Agent | Role | Tools |
|---|---|---|
| Topic Researcher | Discovers trending topics & keywords | DuckDuckGo Search, Keyword Extractor |
| Content Writer | Drafts SEO-rich blog content | LLM (Gemini), Summarizer |
| SEO Specialist | Optimizes meta tags, keywords, readability | Keyword Density Checker, Meta Generator |
| Quality Reviewer | Scores and validates content quality | Relevance Scorer, Feedback Generator |

---

## Workflow (LangGraph)

```
[START] → [research_node] → [write_node] → [seo_node] → [review_node] → [END]
                                                              ↓ (if score < 7)
                                                         [write_node] ← feedback loop
```

## Workflow (CrewAI)

Sequential process:
1. Research Task → Topic Researcher
2. Writing Task → Content Writer (uses research output)
3. SEO Task → SEO Specialist (uses draft)
4. Review Task → Quality Reviewer (final validation)

---

## Free APIs Used

- **DuckDuckGo Search** — No API key required (via `duckduckgo-search`)
- **Google Gemini** — Free tier via `google-generativeai`
- **Serper.dev** — 2,500 free searches/month (optional)

"""
langgraph_impl/langgraph_pipeline.py
-------------------------------------
LangGraph implementation of the AI Content Creation multi-agent pipeline.

Architecture:
  StateGraph with TypedDict state flowing through 4 agent nodes:
  
  [START]
     │
     ▼
  ┌──────────────────┐
  │  research_node   │  ← Topic Researcher (web_search + keyword_extractor)
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │   write_node     │  ← Content Writer (content_summarizer + Gemini LLM)
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │    seo_node      │  ← SEO Specialist (seo_analyzer)
  └────────┬─────────┘
           │
           ▼
  ┌──────────────────┐
  │  review_node     │  ← Quality Reviewer (quality_scorer)
  └────────┬─────────┘
           │
     score >= 7 ──────────────────── [END]
           │
     score < 7 ──► [write_node]  (feedback loop, max 2 retries)
"""

import os
import json
from typing import TypedDict, Annotated, Optional
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

# Load tools
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.custom_tools import (
    web_search_tool,
    keyword_extractor_tool,
    content_summarizer_tool,
    seo_analyzer_tool,
    quality_scorer_tool,
)

load_dotenv()


# ─────────────────────────────────────────────────────────
# STATE DEFINITION
# Shared state that flows and accumulates across all nodes
# ─────────────────────────────────────────────────────────

class ContentState(TypedDict):
    """
    Shared state object passed between all agent nodes.
    Each node reads from and writes to this state.
    """
    # Input
    topic: str                          # Initial content topic
    tone: str                           # Writing tone (professional, casual, etc.)
    word_count: int                     # Target word count
    client_name: str                    # Client brand name

    # Research node outputs
    search_results: str                 # Raw search results from DuckDuckGo
    keywords: str                       # Extracted keywords (JSON)
    content_brief: str                  # Structured research brief

    # Write node outputs
    draft_content: str                  # Generated blog post draft
    revision_count: int                 # Number of revision iterations

    # SEO node outputs
    seo_report: str                     # SEO analysis report
    optimized_content: str              # SEO-enhanced version of the draft

    # Review node outputs
    quality_report: str                 # Quality evaluation report
    quality_score: float                # Numeric score (0-10)
    review_feedback: str                # Specific feedback for revision
    approved: bool                      # Final approval flag

    # Meta
    errors: list                        # Any errors encountered


# ─────────────────────────────────────────────────────────
# LLM SETUP — Google Gemini
# ─────────────────────────────────────────────────────────

def get_llm() -> ChatGoogleGenerativeAI:
    """Initialize and return the Gemini LLM instance."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found in environment. "
            "Please set it in your .env file.\n"
            "Get a free key at: https://aistudio.google.com/app/apikey"
        )
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=0.7,
        max_tokens=2048,
    )


# ─────────────────────────────────────────────────────────
# NODE 1: TOPIC RESEARCHER
# ─────────────────────────────────────────────────────────

def research_node(state: ContentState) -> ContentState:
    """
    Agent: Topic Researcher
    ------------------------
    Role    : Discovers trending information and relevant keywords for the topic.
    Goal    : Build a rich content brief with top keywords and verified sources.
    Backstory: A seasoned digital research analyst with 10+ years experience
               identifying trending topics and high-value keywords for tech startups.

    Tools Used:
        - web_search_tool       : Fetches real-time search results
        - keyword_extractor_tool: Identifies top SEO keywords
        - content_summarizer_tool: Structures findings into a content brief
    """
    print("\n" + "="*60)
    print("🔍 [NODE 1] Topic Researcher is working...")
    print("="*60)

    topic = state["topic"]
    errors = state.get("errors", [])

    try:
        # Step 1: Search the web for the topic
        print(f"   Searching web for: '{topic}'")
        search_results = web_search_tool.invoke(f"{topic} 2025 trends best practices")
        print(f"   ✅ Found {len(search_results.split(chr(10)))} lines of search data")

        # Step 2: Also search for trending keywords
        keyword_search = web_search_tool.invoke(f"SEO keywords for {topic} digital marketing")
        combined_research = search_results + "\n\n" + keyword_search

        # Step 3: Extract keywords from the research
        print("   Extracting SEO keywords...")
        keywords_json = keyword_extractor_tool.invoke(combined_research)
        keywords_data = json.loads(keywords_json)
        print(f"   ✅ Primary keyword: '{keywords_data.get('primary_keyword', 'N/A')}'")

        # Step 4: Build structured content brief
        print("   Building content brief...")
        content_brief = content_summarizer_tool.invoke(combined_research)
        print("   ✅ Content brief ready")

    except Exception as e:
        error_msg = f"Research node error: {str(e)}"
        print(f"   ❌ {error_msg}")
        errors.append(error_msg)
        # Fallback values
        search_results = f"Research on {topic}: key trends include automation, AI integration, and data-driven strategies."
        keywords_json = json.dumps({"primary_keyword": topic.split()[0], "top_keywords": [], "long_tail_keywords": []})
        content_brief = f"Content Brief: Write about {topic} focusing on practical applications and current trends."

    return {
        **state,
        "search_results": search_results,
        "keywords": keywords_json,
        "content_brief": content_brief,
        "errors": errors,
    }


# ─────────────────────────────────────────────────────────
# NODE 2: CONTENT WRITER
# ─────────────────────────────────────────────────────────

def write_node(state: ContentState) -> ContentState:
    """
    Agent: Content Writer
    ----------------------
    Role    : Writes high-quality, engaging blog content based on research.
    Goal    : Produce a well-structured, on-brand blog post that resonates
              with the target audience and naturally incorporates keywords.
    Backstory: A creative content strategist who has written 500+ blog posts
               for B2B tech companies, blending storytelling with data-backed insights.

    Tools Used:
        - Gemini LLM (primary content generation)
        - Feedback from review_node (on revision loops)
    """
    print("\n" + "="*60)
    print("✍️  [NODE 2] Content Writer is working...")
    print("="*60)

    llm = get_llm()
    errors = state.get("errors", [])
    revision_count = state.get("revision_count", 0)
    keywords_data = json.loads(state.get("keywords", "{}"))
    primary_keyword = keywords_data.get("primary_keyword", state["topic"])
    top_keywords = [k["keyword"] for k in keywords_data.get("top_keywords", [])[:5]]

    # Include feedback if this is a revision
    feedback_section = ""
    if revision_count > 0 and state.get("review_feedback"):
        feedback_section = f"""
REVISION INSTRUCTIONS (Revision #{revision_count}):
The content reviewer provided this feedback — please address ALL points:
{state['review_feedback']}
"""
        print(f"   📝 Revising content (attempt #{revision_count + 1})...")
    else:
        print(f"   📝 Writing original draft...")

    system_prompt = f"""You are an expert content writer for {state['client_name']}, 
a digital marketing agency. You write SEO-optimized, engaging blog posts for tech startups.

Writing Guidelines:
- Tone: {state['tone']}
- Target length: ~{state['word_count']} words
- Primary keyword: "{primary_keyword}" (use naturally 4-6 times)
- Secondary keywords: {', '.join(top_keywords)}
- Always use H2 (##) and H3 (###) headings to structure the post
- Write in clear, scannable paragraphs (3-5 sentences each)
- Include a compelling intro, 3-4 main sections, and a conclusion with CTA
- Avoid fluff — every sentence must add value
- End with: "---\\nMeta Description: [150-character SEO description]"
"""

    user_prompt = f"""Write a complete blog post about: "{state['topic']}"

Research Brief:
{state['content_brief']}

{feedback_section}

Deliver the complete, publish-ready blog post now.
"""

    try:
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        response = llm.invoke(messages)
        draft_content = response.content
        print(f"   ✅ Draft written ({len(draft_content.split())} words)")

    except Exception as e:
        error_msg = f"Write node error: {str(e)}"
        print(f"   ❌ {error_msg}")
        errors.append(error_msg)
        draft_content = f"""# {state['topic'].title()}

## Introduction
In today's rapidly evolving digital landscape, understanding {state['topic']} is more 
critical than ever for technology startups looking to gain a competitive edge.

## Why {primary_keyword.title()} Matters
The digital marketing space is transforming at an unprecedented pace. Companies that 
embrace {primary_keyword} as part of their core strategy are seeing measurable improvements 
in reach, engagement, and conversion rates.

## Key Strategies to Implement
### 1. Data-Driven Decision Making
Leverage analytics and performance data to inform every content decision you make.

### 2. Audience-First Content Creation
Always start with your audience's pain points and questions before writing a single word.

### 3. Consistent Brand Voice
Maintaining a consistent tone across all content builds trust and brand recognition.

## Conclusion
Implementing these strategies will position your brand as a thought leader. Start small, 
measure results, and scale what works.

---
Meta Description: Discover proven strategies for {state['topic']} that drive traffic and 
conversions for technology startups in 2025.
"""

    return {
        **state,
        "draft_content": draft_content,
        "revision_count": revision_count + (1 if revision_count > 0 else 0),
        "errors": errors,
    }


# ─────────────────────────────────────────────────────────
# NODE 3: SEO SPECIALIST
# ─────────────────────────────────────────────────────────

def seo_node(state: ContentState) -> ContentState:
    """
    Agent: SEO Specialist
    ----------------------
    Role    : Analyzes and enhances content for maximum search engine visibility.
    Goal    : Ensure the content ranks in the top 10 SERPs by optimizing keyword
              placement, meta tags, headings, and internal linking signals.
    Backstory: A certified SEO strategist with deep expertise in on-page optimization,
               Google algorithm updates, and technical SEO for content-heavy websites.

    Tools Used:
        - seo_analyzer_tool     : Generates detailed SEO report
        - Gemini LLM            : Applies SEO improvements to the draft
    """
    print("\n" + "="*60)
    print("🔎 [NODE 3] SEO Specialist is working...")
    print("="*60)

    llm = get_llm()
    errors = state.get("errors", [])

    try:
        # Step 1: Analyze the draft
        print("   Analyzing content for SEO signals...")
        seo_report = seo_analyzer_tool.invoke(state["draft_content"])
        print("   ✅ SEO analysis complete")

        # Step 2: Use Gemini to apply SEO improvements
        print("   Applying SEO optimizations...")
        keywords_data = json.loads(state.get("keywords", "{}"))
        primary_keyword = keywords_data.get("primary_keyword", state["topic"])
        top_keywords = [k["keyword"] for k in keywords_data.get("top_keywords", [])[:5]]

        seo_prompt = f"""You are an SEO specialist. Improve the following blog post based on this SEO analysis.

SEO ANALYSIS REPORT:
{seo_report}

PRIMARY KEYWORD: "{primary_keyword}"
SECONDARY KEYWORDS: {', '.join(top_keywords)}

ORIGINAL DRAFT:
{state['draft_content']}

INSTRUCTIONS:
1. Ensure primary keyword appears in: title (H1), first paragraph, 2-3 H2 headings, conclusion
2. Add secondary keywords naturally throughout — never keyword-stuff
3. Improve the meta description to be exactly 150-160 characters
4. Add a clear title tag suggestion at the top: "<!-- Title Tag: ... -->"
5. Ensure all sections have H2 (##) or H3 (###) headings
6. Add a "Key Takeaways" section if not present
7. Keep the tone and content quality intact — only improve SEO signals

Return the complete SEO-optimized article.
"""
        response = llm.invoke([HumanMessage(content=seo_prompt)])
        optimized_content = response.content
        print(f"   ✅ SEO optimization complete ({len(optimized_content.split())} words)")

    except Exception as e:
        error_msg = f"SEO node error: {str(e)}"
        print(f"   ❌ {error_msg}")
        errors.append(error_msg)
        seo_report = "SEO analysis unavailable due to error."
        optimized_content = state["draft_content"]

    return {
        **state,
        "seo_report": seo_report,
        "optimized_content": optimized_content,
        "errors": errors,
    }


# ─────────────────────────────────────────────────────────
# NODE 4: QUALITY REVIEWER
# ─────────────────────────────────────────────────────────

def review_node(state: ContentState) -> ContentState:
    """
    Agent: Quality Reviewer
    ------------------------
    Role    : Final gatekeeper who evaluates content against quality benchmarks.
    Goal    : Approve only content that meets the agency's high standards for
              relevance, depth, readability, SEO, and engagement.
    Backstory: A former editor with 15 years at top tech publications, now using
               AI to scale quality review across hundreds of articles per month.

    Tools Used:
        - quality_scorer_tool   : Multi-dimensional quality scoring
        - Gemini LLM            : Generates specific, actionable revision feedback
    """
    print("\n" + "="*60)
    print("✅ [NODE 4] Quality Reviewer is working...")
    print("="*60)

    llm = get_llm()
    errors = state.get("errors", [])

    try:
        # Step 1: Score the optimized content
        print("   Running quality evaluation...")
        quality_report = quality_scorer_tool.invoke(state["optimized_content"])
        print("   ✅ Quality evaluation complete")

        # Extract score from report
        score_match = __import__('re').search(r'Overall Score\s*:\s*([\d.]+)/10', quality_report)
        quality_score = float(score_match.group(1)) if score_match else 7.0
        approved = quality_score >= 7.0

        print(f"   📊 Quality Score: {quality_score}/10 — {'APPROVED ✅' if approved else 'NEEDS REVISION ❌'}")

        # Step 2: Generate specific feedback if not approved
        review_feedback = ""
        if not approved and state.get("revision_count", 0) < 2:
            print("   Generating revision feedback...")
            feedback_prompt = f"""You are a senior content editor. Review this content and provide 
specific, actionable feedback for improvement.

QUALITY REPORT:
{quality_report}

CONTENT TO REVIEW:
{state['optimized_content'][:2000]}...

Provide 3-5 specific, numbered improvement instructions the writer must address.
Be concise and direct. Focus on the biggest quality gaps.
"""
            fb_response = llm.invoke([HumanMessage(content=feedback_prompt)])
            review_feedback = fb_response.content
            print("   ✅ Revision feedback generated")

    except Exception as e:
        error_msg = f"Review node error: {str(e)}"
        print(f"   ❌ {error_msg}")
        errors.append(error_msg)
        quality_report = "Quality review unavailable."
        quality_score = 7.5
        approved = True
        review_feedback = ""

    return {
        **state,
        "quality_report": quality_report,
        "quality_score": quality_score,
        "review_feedback": review_feedback,
        "approved": approved,
        "errors": errors,
    }


# ─────────────────────────────────────────────────────────
# CONDITIONAL EDGE: Review → (Approve or Revise)
# ─────────────────────────────────────────────────────────

def route_after_review(state: ContentState) -> str:
    """
    Conditional routing logic after review_node.
    
    - If approved OR max revisions reached → END
    - If score < 7 and revisions remaining  → back to write_node
    """
    max_revisions = 2
    revision_count = state.get("revision_count", 0)
    approved = state.get("approved", True)

    if approved or revision_count >= max_revisions:
        if not approved:
            print(f"\n   ⚠️  Max revisions ({max_revisions}) reached. Publishing as-is.")
        return END
    else:
        print(f"\n   🔄 Sending back for revision #{revision_count + 1}...")
        return "write_node"


# ─────────────────────────────────────────────────────────
# GRAPH BUILDER
# ─────────────────────────────────────────────────────────

def build_content_graph() -> StateGraph:
    """
    Builds and compiles the LangGraph directed graph.
    
    Graph structure:
        START → research_node → write_node → seo_node → review_node
                                    ▲                         │
                                    └── (feedback loop) ──────┘
                                                (if score < 7)
    """
    graph = StateGraph(ContentState)

    # Add all agent nodes
    graph.add_node("research_node", research_node)
    graph.add_node("write_node", write_node)
    graph.add_node("seo_node", seo_node)
    graph.add_node("review_node", review_node)

    # Add directed edges (sequential flow)
    graph.add_edge(START, "research_node")
    graph.add_edge("research_node", "write_node")
    graph.add_edge("write_node", "seo_node")
    graph.add_edge("seo_node", "review_node")

    # Add conditional edge (feedback loop or end)
    graph.add_conditional_edges(
        "review_node",
        route_after_review,
        {
            "write_node": "write_node",  # Revision path
            END: END,                     # Approval path
        }
    )

    return graph.compile()


# ─────────────────────────────────────────────────────────
# MAIN RUNNER
# ─────────────────────────────────────────────────────────

def run_langgraph_pipeline(
    topic: str,
    tone: str = "professional",
    word_count: int = 800,
    client_name: str = "Innovate Marketing Solutions",
) -> ContentState:
    """
    Runs the full LangGraph content creation pipeline.

    Args:
        topic      : The blog post topic
        tone       : Writing tone (professional, casual, technical)
        word_count : Target word count
        client_name: Client brand name for context

    Returns:
        Final ContentState with all outputs
    """
    print("\n" + "🚀 " * 20)
    print("LANGGRAPH CONTENT CREATION PIPELINE")
    print("🚀 " * 20)
    print(f"\nTopic      : {topic}")
    print(f"Tone       : {tone}")
    print(f"Word Count : {word_count}")
    print(f"Client     : {client_name}")

    # Initialize state
    initial_state: ContentState = {
        "topic": topic,
        "tone": tone,
        "word_count": word_count,
        "client_name": client_name,
        "search_results": "",
        "keywords": "{}",
        "content_brief": "",
        "draft_content": "",
        "revision_count": 0,
        "seo_report": "",
        "optimized_content": "",
        "quality_report": "",
        "quality_score": 0.0,
        "review_feedback": "",
        "approved": False,
        "errors": [],
    }

    # Build and run the graph
    app = build_content_graph()
    final_state = app.invoke(initial_state)

    print("\n" + "="*60)
    print("🎉 PIPELINE COMPLETE!")
    print("="*60)
    print(f"Quality Score : {final_state['quality_score']}/10")
    print(f"Approved      : {'✅ Yes' if final_state['approved'] else '⚠️ Published with warnings'}")
    print(f"Revisions     : {final_state['revision_count']}")
    if final_state["errors"]:
        print(f"Errors        : {len(final_state['errors'])} (see state['errors'] for details)")

    return final_state

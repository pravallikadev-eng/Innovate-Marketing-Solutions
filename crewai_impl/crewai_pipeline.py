"""
crewai_impl/crewai_pipeline.py
-------------------------------
CrewAI implementation of the AI Content Creation multi-agent pipeline.

Architecture:
  Sequential Crew Process with 4 specialized agents:
  
  ┌─────────────────────────────────────────────────────────────┐
  │                        CREW: ContentCrew                    │
  │                                                             │
  │  Agent 1: Topic Researcher                                  │
  │  Task 1 : research_task → produces: research_report         │
  │               │                                             │
  │               ▼ (context passed automatically)              │
  │  Agent 2: Content Writer                                     │
  │  Task 2 : writing_task → produces: draft_blog_post          │
  │               │                                             │
  │               ▼                                             │
  │  Agent 3: SEO Specialist                                    │
  │  Task 3 : seo_task → produces: seo_optimized_content        │
  │               │                                             │
  │               ▼                                             │
  │  Agent 4: Quality Reviewer                                  │
  │  Task 4 : review_task → produces: final_content             │
  └─────────────────────────────────────────────────────────────┘
  
  Process: Sequential (each task output feeds into the next)
"""

import os
import sys
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process
from crewai.tools import tool as crewai_tool
from langchain_google_genai import ChatGoogleGenerativeAI

# Load tools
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
# LLM SETUP — Google Gemini for CrewAI
# ─────────────────────────────────────────────────────────

def get_gemini_llm() -> ChatGoogleGenerativeAI:
    """Initialize Gemini LLM for CrewAI agents."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found.\n"
            "Get a free key at: https://aistudio.google.com/app/apikey\n"
            "Then add it to your .env file as: GOOGLE_API_KEY=your_key_here"
        )
    return ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        google_api_key=api_key,
        temperature=0.7,
        max_tokens=2048,
    )


# ─────────────────────────────────────────────────────────
# AGENT DEFINITIONS
# ─────────────────────────────────────────────────────────

def create_agents(llm) -> dict:
    """
    Creates and returns all 4 agents with their roles, goals, and backstories.
    
    Returns:
        Dict with keys: researcher, writer, seo_specialist, reviewer
    """

    # ── Agent 1: Topic Researcher ──────────────────────────
    researcher = Agent(
        role="Senior Topic Researcher and Keyword Strategist",

        goal=(
            "Discover the most relevant, trending topics and high-value SEO keywords "
            "for the given subject. Produce a comprehensive content brief that equips "
            "the content writer with actionable insights, verified sources, and a clear "
            "content strategy."
        ),

        backstory=(
            "You are a seasoned digital research analyst with over 10 years of experience "
            "working with tech startups and digital marketing agencies. You have an uncanny "
            "ability to spot emerging trends before they go mainstream, and your keyword "
            "research has helped dozens of companies reach page 1 of Google. You believe "
            "in data-driven content strategy — every piece of content should be backed by "
            "research, not guesswork. You're methodical, thorough, and pride yourself on "
            "delivering briefs that make writers' jobs easy."
        ),

        tools=[web_search_tool, keyword_extractor_tool, content_summarizer_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=3,
        memory=True,
    )

    # ── Agent 2: Content Writer ────────────────────────────
    writer = Agent(
        role="Expert Content Writer and Brand Storyteller",

        goal=(
            "Write a compelling, high-quality blog post that naturally integrates "
            "the researched keywords, follows the content brief, matches the client's "
            "tone and style, and provides genuine value to the reader. The post should "
            "be engaging from the first sentence to the final call-to-action."
        ),

        backstory=(
            "You are a prolific content strategist and writer who has authored 500+ blog posts "
            "for B2B technology companies across SaaS, AI, cybersecurity, and cloud computing "
            "sectors. Your writing philosophy: every article should solve a problem, tell a story, "
            "or teach something new. You never write fluff — each sentence earns its place. "
            "You have a gift for translating complex tech concepts into clear, engaging language "
            "that resonates with both technical and non-technical audiences. You naturally weave "
            "keywords into content without it ever feeling forced."
        ),

        tools=[content_summarizer_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=3,
        memory=True,
    )

    # ── Agent 3: SEO Specialist ────────────────────────────
    seo_specialist = Agent(
        role="Technical SEO Specialist and On-Page Optimization Expert",

        goal=(
            "Analyze the content draft and optimize it for maximum search engine visibility. "
            "Ensure the primary keyword appears in strategic positions, meta tags are compelling "
            "and within character limits, headings follow SEO best practices, and the content "
            "structure supports featured snippet opportunities."
        ),

        backstory=(
            "You are a Google-certified SEO strategist with 8 years of experience optimizing "
            "content for competitive tech and marketing niches. You've helped clients achieve "
            "top-10 SERP rankings for keywords with 50,000+ monthly searches. You live and breathe "
            "Google's Search Quality Rater Guidelines and stay ahead of every core algorithm update. "
            "Your approach: on-page SEO isn't about tricks — it's about making Google's job easier "
            "by creating the clearest, most structured, most useful content on the topic. You never "
            "sacrifice readability for keyword density."
        ),

        tools=[seo_analyzer_tool, keyword_extractor_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=3,
        memory=True,
    )

    # ── Agent 4: Quality Reviewer ──────────────────────────
    reviewer = Agent(
        role="Senior Content Quality Reviewer and Editorial Director",

        goal=(
            "Evaluate the SEO-optimized content against the agency's quality standards. "
            "Provide a final quality score, identify any remaining weaknesses, and either "
            "approve the content for publishing or return it with specific, actionable "
            "feedback. Ensure the final output is polished, accurate, and publication-ready."
        ),

        backstory=(
            "You are a former editor-in-chief at a leading tech publication, with 15 years "
            "of experience shaping editorial standards for digital media. You've reviewed "
            "thousands of articles and have an eye for both big-picture quality issues "
            "(weak structure, unclear thesis) and fine-grained problems (passive voice overuse, "
            "unsupported claims). You're fair but demanding — you only approve content you'd "
            "be proud to put your name on. You believe AI-generated content needs a human-level "
            "editorial eye to truly shine, and you provide feedback that makes writers better."
        ),

        tools=[quality_scorer_tool],
        llm=llm,
        verbose=True,
        allow_delegation=False,
        max_iter=3,
        memory=True,
    )

    return {
        "researcher": researcher,
        "writer": writer,
        "seo_specialist": seo_specialist,
        "reviewer": reviewer,
    }


# ─────────────────────────────────────────────────────────
# TASK DEFINITIONS
# ─────────────────────────────────────────────────────────

def create_tasks(agents: dict, topic: str, tone: str, word_count: int, client_name: str) -> list:
    """
    Creates all 4 tasks with descriptions, expected outputs, and agent assignments.
    Context chaining ensures each task receives the output of its predecessor.
    
    Args:
        agents     : Dict of agent objects
        topic      : Content topic
        tone       : Writing tone
        word_count : Target word count
        client_name: Client name for brand context
    
    Returns:
        List of Task objects in execution order
    """

    # ── Task 1: Topic Research ─────────────────────────────
    research_task = Task(
        description=(
            f"Conduct thorough research on the topic: '{topic}' for {client_name}.\n\n"
            "You MUST complete these steps in order:\n"
            f"1. Use web_search to search for '{topic} 2025 trends statistics'\n"
            f"2. Use web_search again for 'best SEO keywords {topic} digital marketing'\n"
            "3. Use keyword_extractor on the combined search results to identify top keywords\n"
            "4. Use content_summarizer to build a structured content brief\n\n"
            "Your output must include:\n"
            "- Primary keyword (the single most important SEO term)\n"
            "- Top 5-8 secondary keywords\n"
            "- 3-5 long-tail keyword phrases\n"
            "- 5-6 key facts or data points from research\n"
            "- Recommended content angles (at least 3)\n"
            "- Suggested article structure with section names\n"
            "- 2-3 competitor or reference URLs found in search"
        ),

        expected_output=(
            "A comprehensive content research brief containing:\n"
            "1. PRIMARY KEYWORD: [keyword]\n"
            "2. SECONDARY KEYWORDS: [comma-separated list]\n"
            "3. LONG-TAIL KEYWORDS: [list with search intent notes]\n"
            "4. KEY FINDINGS: [numbered list of 5-6 research insights]\n"
            "5. CONTENT ANGLES: [3 suggested approaches]\n"
            "6. RECOMMENDED STRUCTURE: [outline with section headings]\n"
            "7. REFERENCE URLS: [2-3 relevant sources]"
        ),

        agent=agents["researcher"],
        output_file=None,
    )

    # ── Task 2: Content Writing ────────────────────────────
    writing_task = Task(
        description=(
            f"Write a complete, high-quality blog post for {client_name} based on the research brief provided.\n\n"
            f"REQUIREMENTS:\n"
            f"- Topic: '{topic}'\n"
            f"- Tone: {tone}\n"
            f"- Target length: {word_count} words (minimum 700, aim for {word_count})\n"
            f"- Use the primary keyword from the research brief in: H1 title, intro paragraph, "
            f"at least 2 H2 headings, and the conclusion\n"
            f"- Naturally incorporate secondary keywords throughout\n\n"
            "STRUCTURE REQUIRED:\n"
            "1. Compelling H1 title with primary keyword\n"
            "2. Hook introduction (80-120 words) — start with a question, stat, or bold claim\n"
            "3. 3-4 main sections with H2 (##) headings\n"
            "4. Sub-points under each section with H3 (###) where appropriate\n"
            "5. 'Key Takeaways' section with 3-5 bullet points\n"
            "6. Conclusion with clear Call-to-Action (CTA) for the client\n"
            "7. Meta description line at the end (150-160 chars): '**Meta Description:** [text]'\n\n"
            "DO NOT use generic filler. Every paragraph must provide specific, actionable value."
        ),

        expected_output=(
            f"A complete, publish-ready blog post of approximately {word_count} words that:\n"
            "- Has a compelling H1 title with the primary keyword\n"
            "- Opens with an engaging hook\n"
            "- Contains 3-4 H2-headed sections with substantive content\n"
            "- Includes a 'Key Takeaways' section\n"
            "- Ends with a conclusion and clear CTA\n"
            "- Closes with a meta description on the final line\n"
            f"- Maintains a {tone} tone throughout"
        ),

        agent=agents["writer"],
        context=[research_task],  # Receives research_task output as context
    )

    # ── Task 3: SEO Optimization ───────────────────────────
    seo_task = Task(
        description=(
            "Perform a thorough SEO audit and optimization of the blog post draft provided.\n\n"
            "STEP 1 — ANALYZE:\n"
            "Use the seo_analyzer tool on the draft content to get a detailed SEO report.\n"
            "Use keyword_extractor on the draft to verify keyword distribution.\n\n"
            "STEP 2 — OPTIMIZE:\n"
            "Review the draft and make these specific SEO improvements:\n"
            "1. Title tag: Create an optimized title (50-60 chars) with primary keyword near the front\n"
            "2. Meta description: Refine to exactly 150-160 chars — compelling + includes primary keyword\n"
            "3. Keyword placement: Verify primary keyword in H1, first 100 words, at least 2 H2s\n"
            "4. Heading hierarchy: Ensure logical H1 → H2 → H3 structure\n"
            "5. Internal linking anchors: Suggest 2-3 places for internal link placement\n"
            "6. Featured snippet optimization: Format one section as a definition or numbered list\n"
            "7. Readability: Break any sentences over 30 words; vary sentence length\n\n"
            "STEP 3 — DELIVER:\n"
            "Return the complete optimized article followed by an SEO Summary block."
        ),

        expected_output=(
            "The complete SEO-optimized blog post followed by:\n\n"
            "--- SEO OPTIMIZATION SUMMARY ---\n"
            "Title Tag (60 chars): [optimized title]\n"
            "Meta Description (155 chars): [optimized meta]\n"
            "Primary Keyword Density: [X]%\n"
            "Keyword Placement: [checklist of where keyword appears]\n"
            "Readability Score: [assessment]\n"
            "Recommendations Implemented: [list of changes made]\n"
            "Remaining Recommendations: [any still to address]"
        ),

        agent=agents["seo_specialist"],
        context=[research_task, writing_task],  # Gets both research and draft
    )

    # ── Task 4: Quality Review ─────────────────────────────
    review_task = Task(
        description=(
            "Conduct the final quality review of the SEO-optimized blog post.\n\n"
            "STEP 1 — SCORE:\n"
            "Use the quality_scorer tool on the optimized content to get objective scores.\n\n"
            "STEP 2 — EDITORIAL REVIEW:\n"
            "Assess the content against these editorial standards:\n"
            "✦ Accuracy: Are all claims reasonable and coherent? Flag any unsupported assertions.\n"
            "✦ Relevance: Does the entire article stay on topic? Remove tangents.\n"
            "✦ Originality: Does the content offer a unique perspective or new information?\n"
            "✦ Flow: Does the article read naturally from intro to conclusion?\n"
            "✦ Brand Alignment: Does the tone match the client's professional standard?\n"
            "✦ CTA Effectiveness: Is the call-to-action clear, specific, and compelling?\n\n"
            "STEP 3 — FINALIZE:\n"
            "Make minor copy edits (fix typos, improve weak sentences).\n"
            "Add a final quality assessment block at the end.\n"
            "If score >= 7.0: Mark as APPROVED FOR PUBLISHING.\n"
            "If score < 7.0: List specific revisions needed."
        ),

        expected_output=(
            "The final, publication-ready article with all improvements applied, followed by:\n\n"
            "=== FINAL QUALITY ASSESSMENT ===\n"
            "Overall Score: [X]/10\n"
            "Depth/Length: [score]/10\n"
            "Structure: [score]/10\n"
            "Readability: [score]/10\n"
            "SEO Score: [score]/10\n"
            "Engagement: [score]/10\n\n"
            "Editorial Notes: [specific observations]\n"
            "Status: APPROVED FOR PUBLISHING / REQUIRES REVISION\n"
            "Revision Notes (if any): [specific items to address]"
        ),

        agent=agents["reviewer"],
        context=[research_task, writing_task, seo_task],  # Full context chain
        output_file="outputs/crewai_final_output.txt",   # Auto-save to file
    )

    return [research_task, writing_task, seo_task, review_task]


# ─────────────────────────────────────────────────────────
# CREW ASSEMBLY
# ─────────────────────────────────────────────────────────

def build_content_crew(topic: str, tone: str, word_count: int, client_name: str) -> Crew:
    """
    Assembles the full CrewAI crew with agents, tasks, and process configuration.
    
    Args:
        topic      : Blog post topic
        tone       : Writing tone
        word_count : Target word count
        client_name: Client brand name
    
    Returns:
        Compiled Crew ready to kick off
    """
    llm = get_gemini_llm()
    agents = create_agents(llm)
    tasks = create_tasks(agents, topic, tone, word_count, client_name)

    crew = Crew(
        agents=list(agents.values()),
        tasks=tasks,
        process=Process.sequential,   # Tasks run in order, output feeds next task
        verbose=True,                  # Show agent thinking and actions
        memory=False,                  # Disable cross-run memory (stateless per run)
        max_rpm=10,                    # Max 10 API requests per minute (Gemini free tier)
        share_crew=False,
        full_output=True,
    )

    return crew


# ─────────────────────────────────────────────────────────
# MAIN RUNNER
# ─────────────────────────────────────────────────────────

def run_crewai_pipeline(
    topic: str,
    tone: str = "professional",
    word_count: int = 800,
    client_name: str = "Innovate Marketing Solutions",
) -> str:
    """
    Runs the full CrewAI content creation pipeline.
    
    Args:
        topic      : Blog post topic
        tone       : Writing tone (professional, casual, technical)
        word_count : Target word count
        client_name: Client brand name
    
    Returns:
        Final content output as string
    """
    print("\n" + "🚀 " * 20)
    print("CREWAI CONTENT CREATION PIPELINE")
    print("🚀 " * 20)
    print(f"\nTopic      : {topic}")
    print(f"Tone       : {tone}")
    print(f"Word Count : {word_count}")
    print(f"Client     : {client_name}")
    print("\nAssembling crew...")

    crew = build_content_crew(topic, tone, word_count, client_name)

    print("\n" + "="*60)
    print("Crew assembled! Starting sequential task execution...")
    print("="*60 + "\n")

    result = crew.kickoff()

    print("\n" + "="*60)
    print("🎉 CREWAI PIPELINE COMPLETE!")
    print("="*60)
    print("Output saved to: outputs/crewai_final_output.txt")

    return str(result)

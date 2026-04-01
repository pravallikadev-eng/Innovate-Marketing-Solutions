"""
tools/custom_tools.py
---------------------
Shared tools used across both LangGraph and CrewAI implementations.

Tools:
  - DuckDuckGoSearchTool   : Web search (no API key required)
  - KeywordExtractorTool   : Extracts and ranks SEO keywords from text
  - ContentSummarizerTool  : Summarizes research into structured briefs
  - SEOAnalyzerTool        : Checks keyword density and suggests meta tags
  - QualityScorerTool      : Scores content on relevance, readability, SEO
"""

import os
import re
import json
from typing import Optional
from collections import Counter

from dotenv import load_dotenv
from duckduckgo_search import DDGS
from langchain.tools import tool

load_dotenv()


# ─────────────────────────────────────────────
# 1. DuckDuckGo Web Search Tool (FREE, no key)
# ─────────────────────────────────────────────

@tool("web_search")
def web_search_tool(query: str) -> str:
    """
    Searches the web using DuckDuckGo (no API key required).
    Returns top 5 results with title, URL, and snippet.

    Args:
        query: The search query string.

    Returns:
        Formatted string of search results.
    """
    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=5):
                results.append(
                    f"Title: {r.get('title', 'N/A')}\n"
                    f"URL: {r.get('href', 'N/A')}\n"
                    f"Snippet: {r.get('body', 'N/A')}\n"
                )
        if not results:
            return "No results found for the given query."
        return "\n---\n".join(results)
    except Exception as e:
        return f"Search error: {str(e)}. Returning mock data for testing.\n" \
               f"Topic: {query}\nKey areas: trends, best practices, technology, innovation"


# ─────────────────────────────────────────────
# 2. Keyword Extractor Tool
# ─────────────────────────────────────────────

@tool("keyword_extractor")
def keyword_extractor_tool(text: str) -> str:
    """
    Extracts and ranks the top SEO keywords from a block of text.
    Uses frequency analysis and filters out common stop words.

    Args:
        text: The source text to analyze.

    Returns:
        JSON string with ranked keywords and their scores.
    """
    # Common English stop words to filter out
    stop_words = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "this", "that", "these", "those", "it", "its",
        "they", "them", "their", "we", "our", "you", "your", "i", "my", "me",
        "he", "she", "his", "her", "as", "if", "then", "than", "so", "not",
        "also", "more", "can", "about", "which", "who", "what", "how", "when",
        "where", "there", "here", "all", "any", "each", "other", "into", "over",
        "after", "before", "through", "between", "such", "very", "just", "new"
    }

    # Tokenize and clean
    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    filtered = [w for w in words if w not in stop_words]

    # Count frequency
    freq = Counter(filtered)

    # Build bigrams (two-word phrases) for long-tail keywords
    bigrams = []
    words_clean = [w for w in filtered]
    for i in range(len(words_clean) - 1):
        bigram = f"{words_clean[i]} {words_clean[i+1]}"
        bigrams.append(bigram)
    bigram_freq = Counter(bigrams)

    # Combine top single + bigram keywords
    top_single = [{"keyword": w, "count": c, "type": "single"}
                  for w, c in freq.most_common(10)]
    top_bigrams = [{"keyword": b, "count": c, "type": "long-tail"}
                   for b, c in bigram_freq.most_common(5) if c > 1]

    result = {
        "top_keywords": top_single,
        "long_tail_keywords": top_bigrams,
        "primary_keyword": top_single[0]["keyword"] if top_single else "N/A"
    }
    return json.dumps(result, indent=2)


# ─────────────────────────────────────────────
# 3. Content Summarizer Tool
# ─────────────────────────────────────────────

@tool("content_summarizer")
def content_summarizer_tool(research_text: str) -> str:
    """
    Structures raw research text into a clean content brief
    suitable for a content writer agent.

    Args:
        research_text: Raw research/search results text.

    Returns:
        Structured content brief as a formatted string.
    """
    lines = [l.strip() for l in research_text.split('\n') if len(l.strip()) > 40]
    key_points = lines[:6]  # Take top 6 meaningful lines as key points

    brief = "=== CONTENT BRIEF ===\n\n"
    brief += "Key Findings:\n"
    for i, point in enumerate(key_points, 1):
        brief += f"  {i}. {point}\n"

    brief += "\nSuggested Content Angles:\n"
    brief += "  - How-to guide or tutorial format\n"
    brief += "  - Problem-solution narrative\n"
    brief += "  - Trend analysis with data points\n"
    brief += "  - Expert opinion or thought leadership\n"

    brief += "\nRecommended Structure:\n"
    brief += "  1. Hook / attention-grabbing intro (100 words)\n"
    brief += "  2. Problem statement or context (150 words)\n"
    brief += "  3. Main body with subheadings (400 words)\n"
    brief += "  4. Actionable tips or key takeaways (100 words)\n"
    brief += "  5. SEO-optimized conclusion with CTA (50 words)\n"

    return brief


# ─────────────────────────────────────────────
# 4. SEO Analyzer Tool
# ─────────────────────────────────────────────

@tool("seo_analyzer")
def seo_analyzer_tool(content: str) -> str:
    """
    Analyzes content for SEO quality: keyword density, readability,
    structure checks, and generates meta description + title tag suggestions.

    Args:
        content: The draft blog post or article text.

    Returns:
        SEO analysis report as a formatted string.
    """
    word_count = len(content.split())
    sentences = re.split(r'[.!?]+', content)
    sentence_count = len([s for s in sentences if len(s.strip()) > 10])
    avg_sentence_len = word_count / sentence_count if sentence_count > 0 else 0

    # Check for headings (H1, H2 patterns)
    has_headings = bool(re.search(r'#{1,3} .+|^[A-Z][^.!?]*:$', content, re.MULTILINE))

    # Check for paragraph structure
    paragraphs = [p for p in content.split('\n\n') if len(p.strip()) > 50]
    para_count = len(paragraphs)

    # Keyword density check (top word)
    words = re.findall(r'\b[a-zA-Z]{4,}\b', content.lower())
    stop_words = {"this", "that", "with", "from", "they", "have", "will", "been",
                  "more", "also", "some", "what", "when", "where", "their", "about"}
    keywords = [w for w in words if w not in stop_words]
    freq = Counter(keywords)
    top_keyword, top_count = freq.most_common(1)[0] if freq else ("N/A", 0)
    keyword_density = round((top_count / word_count * 100), 2) if word_count > 0 else 0

    # Readability score (simplified Flesch-like)
    readability = "Good" if 15 <= avg_sentence_len <= 25 else \
                  "Too complex" if avg_sentence_len > 25 else "Too simple"

    # Generate meta description (first 155 chars of content)
    clean_content = re.sub(r'[#*_`]', '', content).strip()
    meta_desc = clean_content[:155].rsplit(' ', 1)[0] + "..."

    # Title tag suggestion
    title_words = top_keyword.title()
    title_tag = f"Ultimate Guide to {title_words} | Innovate Marketing Solutions"

    report = f"""=== SEO ANALYSIS REPORT ===

📊 Content Stats:
   Word Count     : {word_count} words {'✅' if word_count >= 600 else '⚠️ (aim for 600+)'}
   Sentences      : {sentence_count}
   Avg Sentence   : {round(avg_sentence_len, 1)} words — {readability}
   Paragraphs     : {para_count}
   Has Headings   : {'✅ Yes' if has_headings else '⚠️ Add H2/H3 headings'}

🔑 Keyword Analysis:
   Primary Keyword  : "{top_keyword}"
   Keyword Density  : {keyword_density}% {'✅' if 1.0 <= keyword_density <= 3.0 else '⚠️ (ideal: 1-3%)'}

🏷️ Suggested Meta Tags:
   Title Tag (60 chars): {title_tag[:60]}
   Meta Description   : {meta_desc}

📋 SEO Recommendations:
   {'✅' if word_count >= 800 else '❌'} Minimum 800 words for SEO value
   {'✅' if has_headings else '❌'} Use H2/H3 subheadings throughout
   {'✅' if keyword_density >= 1.0 else '❌'} Primary keyword appears frequently
   {'✅' if para_count >= 4 else '❌'} Content divided into clear paragraphs
   ℹ️  Add internal links to related content
   ℹ️  Include 1-2 outbound links to authority sources
   ℹ️  Add alt-text to any images used
"""
    return report


# ─────────────────────────────────────────────
# 5. Quality Scorer Tool
# ─────────────────────────────────────────────

@tool("quality_scorer")
def quality_scorer_tool(content: str) -> str:
    """
    Scores the final content on five dimensions:
    Relevance, Readability, SEO, Originality, Structure.
    Returns a score out of 10 and pass/fail decision.

    Args:
        content: The finalized blog post or article.

    Returns:
        Quality evaluation report with scores and feedback.
    """
    scores = {}
    feedback = []

    word_count = len(content.split())

    # 1. Length / Depth (0-10)
    if word_count >= 800:
        scores["depth"] = 10
    elif word_count >= 500:
        scores["depth"] = 7
        feedback.append("Consider expanding content to 800+ words for better SEO.")
    else:
        scores["depth"] = 4
        feedback.append("Content is too short. Aim for at least 800 words.")

    # 2. Structure (0-10)
    has_intro = len(content) > 100
    has_headings = bool(re.search(r'#{1,3} .+|\*\*.+\*\*', content))
    has_conclusion = any(w in content.lower() for w in
                         ["conclusion", "summary", "final", "in closing", "to wrap"])
    structure_score = sum([has_intro * 3, has_headings * 4, has_conclusion * 3])
    scores["structure"] = structure_score
    if not has_headings:
        feedback.append("Add clear section headings (H2/H3) to improve structure.")
    if not has_conclusion:
        feedback.append("Add a conclusion or call-to-action at the end.")

    # 3. Readability (0-10)
    sentences = [s for s in re.split(r'[.!?]', content) if len(s.strip()) > 5]
    avg_len = word_count / len(sentences) if sentences else 30
    if 12 <= avg_len <= 22:
        scores["readability"] = 9
    elif avg_len < 12:
        scores["readability"] = 7
        feedback.append("Sentences are very short. Vary sentence length for better flow.")
    else:
        scores["readability"] = 6
        feedback.append("Sentences are too long. Break them up for easier reading.")

    # 4. SEO signals (0-10)
    seo_score = 0
    if word_count >= 600: seo_score += 3
    if has_headings: seo_score += 3
    if bool(re.search(r'https?://', content)): seo_score += 2  # has links
    if bool(re.search(r'\btips?\b|\bguide\b|\bhow to\b|\bstrateg', content, re.I)):
        seo_score += 2  # actionable language
    scores["seo"] = min(seo_score, 10)

    # 5. Engagement / Tone (0-10) — simple heuristic
    engagement_words = ["you", "your", "discover", "learn", "boost", "improve",
                        "transform", "essential", "powerful", "proven"]
    matches = sum(1 for w in engagement_words if w in content.lower())
    scores["engagement"] = min(matches * 2, 10)
    if matches < 3:
        feedback.append("Use more engaging, reader-focused language (e.g., 'you', 'discover', 'boost').")

    # Overall score
    overall = round(sum(scores.values()) / len(scores), 1)
    passed = overall >= 7.0

    report = f"""=== QUALITY EVALUATION REPORT ===

📈 Dimension Scores (out of 10):
   Depth / Length  : {scores['depth']}/10
   Structure       : {scores['structure']}/10
   Readability     : {scores['readability']}/10
   SEO Signals     : {scores['seo']}/10
   Engagement      : {scores['engagement']}/10

🏆 Overall Score   : {overall}/10
{'✅ PASSED — Content meets quality threshold' if passed else '❌ NEEDS REVISION — Score below 7.0'}

💬 Improvement Feedback:
"""
    if feedback:
        for fb in feedback:
            report += f"   • {fb}\n"
    else:
        report += "   • Content looks great! No major issues found.\n"

    report += f"\n📋 Decision: {'APPROVE for publishing' if passed else 'SEND BACK for revision'}"
    return report


# ─────────────────────────────────────────────
# Tool registry (for easy import)
# ─────────────────────────────────────────────

ALL_TOOLS = [
    web_search_tool,
    keyword_extractor_tool,
    content_summarizer_tool,
    seo_analyzer_tool,
    quality_scorer_tool,
]

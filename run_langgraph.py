"""
run_langgraph.py
-----------------
Entry point for the LangGraph multi-agent content creation pipeline.

Usage:
    python run_langgraph.py
    python run_langgraph.py --topic "AI in healthcare" --tone casual --words 1000

Arguments (all optional):
    --topic   : Blog post topic (default: from .env or hardcoded example)
    --tone    : Writing tone — professional | casual | technical (default: professional)
    --words   : Target word count (default: 800)
    --client  : Client name for context (default: "Innovate Marketing Solutions")
"""

import os
import sys
import argparse
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()


def parse_args():
    parser = argparse.ArgumentParser(
        description="LangGraph AI Content Creation Pipeline"
    )
    parser.add_argument(
        "--topic",
        type=str,
        default=os.getenv("DEFAULT_TOPIC", "AI trends in digital marketing 2025"),
        help="Blog post topic"
    )
    parser.add_argument(
        "--tone",
        type=str,
        default=os.getenv("DEFAULT_TONE", "professional"),
        choices=["professional", "casual", "technical", "conversational"],
        help="Writing tone"
    )
    parser.add_argument(
        "--words",
        type=int,
        default=int(os.getenv("DEFAULT_WORD_COUNT", "800")),
        help="Target word count"
    )
    parser.add_argument(
        "--client",
        type=str,
        default="Innovate Marketing Solutions",
        help="Client name"
    )
    return parser.parse_args()


def save_output(final_state: dict, topic: str) -> str:
    """Saves the pipeline output to a structured text file."""
    os.makedirs("outputs", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_topic = topic.replace(" ", "_").replace("/", "-")[:40]
    filename = f"outputs/langgraph_{safe_topic}_{timestamp}.txt"

    with open(filename, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("AI-POWERED CONTENT CREATION — LangGraph Pipeline Output\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Topic: {topic}\n")
        f.write(f"Quality Score: {final_state.get('quality_score', 'N/A')}/10\n")
        f.write(f"Approved: {'Yes' if final_state.get('approved') else 'No'}\n")
        f.write("=" * 70 + "\n\n")

        f.write("── FINAL OPTIMIZED CONTENT ──\n\n")
        f.write(final_state.get("optimized_content", final_state.get("draft_content", "No content generated.")))
        f.write("\n\n")

        f.write("=" * 70 + "\n")
        f.write("── SEO ANALYSIS REPORT ──\n\n")
        f.write(final_state.get("seo_report", "No SEO report available."))
        f.write("\n\n")

        f.write("=" * 70 + "\n")
        f.write("── QUALITY EVALUATION REPORT ──\n\n")
        f.write(final_state.get("quality_report", "No quality report available."))
        f.write("\n\n")

        f.write("=" * 70 + "\n")
        f.write("── KEYWORD RESEARCH ──\n\n")
        f.write(final_state.get("keywords", "{}"))
        f.write("\n\n")

        if final_state.get("errors"):
            f.write("=" * 70 + "\n")
            f.write("── ERRORS ENCOUNTERED ──\n\n")
            for err in final_state["errors"]:
                f.write(f"• {err}\n")

    return filename


def main():
    args = parse_args()

    # Import here to catch import errors clearly
    try:
        from langgraph_impl.langgraph_pipeline import run_langgraph_pipeline
    except ImportError as e:
        print(f"\n❌ Import error: {e}")
        print("Make sure you've installed requirements: pip install -r requirements.txt")
        sys.exit(1)

    # Run the pipeline
    final_state = run_langgraph_pipeline(
        topic=args.topic,
        tone=args.tone,
        word_count=args.words,
        client_name=args.client,
    )

    # Save output to file
    output_file = save_output(final_state, args.topic)

    print(f"\n📄 Output saved to: {output_file}")
    print("\n── CONTENT PREVIEW (first 500 chars) ──")
    content = final_state.get("optimized_content") or final_state.get("draft_content", "")
    print(content[:500] + "..." if len(content) > 500 else content)


if __name__ == "__main__":
    main()

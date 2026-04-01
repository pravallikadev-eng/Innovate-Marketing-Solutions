"""
run_crewai.py
--------------
Entry point for the CrewAI multi-agent content creation pipeline.

Usage:
    python run_crewai.py
    python run_crewai.py --topic "Machine learning for SEO" --tone technical --words 1000

Arguments (all optional):
    --topic   : Blog post topic
    --tone    : Writing tone — professional | casual | technical (default: professional)
    --words   : Target word count (default: 800)
    --client  : Client name for context
"""

import os
import sys
import argparse
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()


def parse_args():
    parser = argparse.ArgumentParser(
        description="CrewAI AI Content Creation Pipeline"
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


def save_output(result: str, topic: str) -> str:
    """Saves the CrewAI pipeline output to a structured text file."""
    os.makedirs("outputs", exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_topic = topic.replace(" ", "_").replace("/", "-")[:40]
    filename = f"outputs/crewai_{safe_topic}_{timestamp}.txt"

    with open(filename, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("AI-POWERED CONTENT CREATION — CrewAI Pipeline Output\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Topic: {topic}\n")
        f.write("=" * 70 + "\n\n")
        f.write(result)

    return filename


def main():
    args = parse_args()

    # Import here to catch import errors clearly
    try:
        from crewai_impl.crewai_pipeline import run_crewai_pipeline
    except ImportError as e:
        print(f"\n❌ Import error: {e}")
        print("Make sure you've installed requirements: pip install -r requirements.txt")
        sys.exit(1)

    # Run the pipeline
    result = run_crewai_pipeline(
        topic=args.topic,
        tone=args.tone,
        word_count=args.words,
        client_name=args.client,
    )

    # Save output to file
    output_file = save_output(result, args.topic)

    print(f"\n📄 Output saved to: {output_file}")
    print("\n── CONTENT PREVIEW (first 500 chars) ──")
    print(result[:500] + "..." if len(result) > 500 else result)


if __name__ == "__main__":
    main()

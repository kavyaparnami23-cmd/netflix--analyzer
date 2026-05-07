"""
ai_handler.py
-------------
Uses the Groq API to recommend Netflix titles
based on a natural-language mood / preference string.
"""

import os
import pandas as pd
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Read API key from .env
_API_KEY = os.getenv("GROQ_API_KEY", "")


def _configure_groq() -> Groq:
    """Configure and return Groq client."""

    if not _API_KEY:
        raise ValueError(
            "Groq API key not set. "
            "Please add GROQ_API_KEY to your .env file."
        )

    return Groq(api_key=_API_KEY)


def _build_context(
    df: pd.DataFrame,
    mood: str,
    max_titles: int = 200
) -> str:
    """
    Build a compact context string from Netflix dataset.
    """

    mood_lower = mood.lower()

    mask = (
        df["description"].str.lower().str.contains(mood_lower, na=False)
        |
        df["listed_in"].str.lower().str.contains(mood_lower, na=False)
    )

    subset = df[mask]

    # fallback if too few matches
    if len(subset) < 20:
        subset = df.sample(
            n=min(max_titles, len(df)),
            random_state=42
        )
    else:
        subset = subset.head(max_titles)

    lines = []

    for _, row in subset.iterrows():

        duration = row.get("duration", "N/A")

        lines.append(
            f"• {row['title']} "
            f"({row['type']}, {row['release_year']}) "
            f"[{row['listed_in']}] "
            f"— {duration} — "
            f"{row['description'][:120]}"
        )

    return "\n".join(lines)


def get_mood_recommendations(
    df: pd.DataFrame,
    mood: str
) -> str:
    """
    Generate AI-based Netflix recommendations.
    """

    client = _configure_groq()

    context = _build_context(df, mood)

    prompt = f"""
You are a Netflix recommendation expert.

A user described what they want to watch:

"{mood}"

Below is a list of Netflix titles.

Recommend exactly 5 titles that best match the mood.

For each recommendation provide:
1. Title (Year) — Type
2. A short explanation

Only recommend titles from the provided list.

Available titles:
{context}

Respond as a clean numbered list only.
"""

    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model="llama-3.3-70b-versatile",
    )

    return chat_completion.choices[0].message.content
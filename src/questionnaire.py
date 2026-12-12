"""Find skin type from the user's answers (no photo or model needed).

Each answer adds points to one or more skin types; the highest total wins.
Sensitivity is scored separately because any skin type can also be sensitive.
"""
from __future__ import annotations

QUESTIONS = [
    {
        "key": "after_wash",
        "text": "About 1 hour after washing your face (no products), how does it feel?",
        "options": {
            "Tight, rough or flaky": {"dry": 3},
            "Comfortable, not oily or tight": {"normal": 3},
            "Shiny only on forehead, nose and chin (T-zone)": {"combination": 3},
            "Shiny or greasy all over": {"oily": 3},
        },
    },
    {
        "key": "midday",
        "text": "By midday, how does your face look?",
        "options": {
            "Dull, maybe with dry patches": {"dry": 2},
            "Fresh and even": {"normal": 2},
            "Shiny T-zone, normal or dry cheeks": {"combination": 2},
            "Shiny everywhere, I need to blot": {"oily": 2},
        },
    },
    {
        "key": "pores",
        "text": "How do your pores look?",
        "options": {
            "Very small, hard to see": {"dry": 1, "normal": 1},
            "Visible only on the nose / T-zone": {"combination": 2},
            "Large and visible on most of the face": {"oily": 2},
        },
    },
    {
        "key": "breakouts",
        "text": "How often do you get pimples or blackheads?",
        "options": {
            "Rarely": {"dry": 1, "normal": 1},
            "Sometimes, mostly in the T-zone": {"combination": 1},
            "Often": {"oily": 2},
        },
    },
    {
        "key": "moisturiser",
        "text": "How does a rich cream feel on your skin?",
        "options": {
            "Great, my skin drinks it": {"dry": 2},
            "Fine": {"normal": 1},
            "OK on cheeks, too heavy on T-zone": {"combination": 2},
            "Heavy and greasy": {"oily": 2},
        },
    },
]

SENSITIVITY_QUESTION = {
    "key": "sensitivity",
    "text": "Does your skin get red, itchy, stinging or burning after new products, sun or weather changes?",
    "options": {"Never": 0, "Sometimes": 1, "Often": 2},
}

CONCERNS = ["acne", "dark spots / uneven tone", "fine lines / ageing",
            "dryness / dehydration", "redness", "large pores / oil control",
            "dullness", "sun protection"]


def score_answers(answers: dict[str, str]) -> dict:
    """answers: {question_key: chosen option text}. Returns result dict."""
    scores = {"dry": 0, "normal": 0, "oily": 0, "combination": 0}
    for q in QUESTIONS:
        choice = answers.get(q["key"])
        for skin, pts in q["options"].get(choice, {}).items():
            scores[skin] += pts
    total = sum(scores.values()) or 1
    skin_type = max(scores, key=scores.get) if any(scores.values()) else "normal"
    sens_level = SENSITIVITY_QUESTION["options"].get(answers.get("sensitivity"), 0)
    return {
        "skin_type": skin_type,
        "is_sensitive": sens_level >= 1,
        "very_sensitive": sens_level >= 2,
        "confidence": scores[skin_type] / total,
        "scores": scores,
    }

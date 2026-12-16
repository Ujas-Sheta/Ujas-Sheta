"""Run in beginner-ai-lab/ticket_router with Python 3.8+.

python3 route.py "My invoice total changed"
python3 evaluate.py
python3 -m unittest -v

The model counts shared words. A score is a similarity, not a probability.
Practice: Add "receipt amount incorrect" as a billing example in route.py.
Predict which missed ticket will change, then run this report again.
After tuning, write new evaluation messages for a fresh test.
"""
from route import route, REVIEW

# Fictional messages kept separate from the training examples.
CASES = [
    ("My invoice total changed", "billing"),
    ("I was charged twice", "billing"),
    ("Tracking shows a delay", "delivery"),
    ("My parcel arrived late", "delivery"),
    ("Reset my password", "access"),
    ("My login code broke", "access"),
    ("Please check my receipt amount", "billing"),
    ("Opening hours?", REVIEW),
    ("Order", REVIEW),
]


def report(cases):
    correct = reviewed = 0
    for text, expected in cases:
        result = route(text)
        correct += result == expected
        reviewed += result == REVIEW
        if result != expected:
            print(f"{text!r} expected {expected}, got {result}")
    print(f"Expected outcomes: {correct}/{len(cases)}")
    print(f"Sent for review: {reviewed}/{len(cases)}")


if __name__ == "__main__":
    report(CASES)

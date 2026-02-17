import json
from collections import defaultdict, Counter

FEEDBACK_FILE = "feedback_log.jsonl"

def parse_feedback_entries(filepath):
    entries = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                entries.append(entry)
            except Exception:
                continue
    return entries

def analyze_feedback(entries):
    ratings = []
    intent_ratings = defaultdict(list)
    agent_ratings = defaultdict(list)
    ratings_dist = Counter()

    for entry in entries:
        rating = entry.get("user_feedback")
        if rating is None:
            continue
        ratings.append(rating)
        # By intent
        intent = entry.get("matched_intent")
        if intent:
            intent_ratings[intent].append(rating)
        # By agent
        for agent in entry.get("agents_used", []):
            agent_ratings[agent].append(rating)
        # Distribution
        ratings_dist[rating] += 1

    total = len(ratings)
    avg_rating = sum(ratings) / total if total else 0
    return {
        "total": total,
        "avg": avg_rating,
        "intent_ratings": intent_ratings,
        "agent_ratings": agent_ratings,
        "ratings_dist": ratings_dist
    }

def print_analysis(stats):
    print(f"Total feedback entries: {stats['total']}")
    print(f"Average rating: {stats['avg']:.2f}\n")

    # Ratings by intent (top 5 by count)
    print("Ratings by intent (top 5):")
    intents_sorted = sorted(stats["intent_ratings"].items(), key=lambda x: len(x[1]), reverse=True)
    for i, (intent, ratings) in enumerate(intents_sorted[:5]):
        avg = sum(ratings) / len(ratings) if ratings else 0
        print(f"  - \"{intent[:40]}{'...' if len(intent)>40 else ''}\": avg {avg:.2f} ({len(ratings)} entries)")
    if len(intents_sorted) > 5:
        print("  ... ({} more intents)".format(len(intents_sorted)-5))

    # Ratings by agent
    print("\nRatings by agent:")
    for agent, ratings in stats["agent_ratings"].items():
        avg = sum(ratings) / len(ratings) if ratings else 0
        print(f"  - {agent:<9}: avg {avg:.2f} ({len(ratings)} entries)")

    # Ratings distribution (compact)
    print("\nRatings distribution:")
    dist_str = " | ".join(f"{rating}: {stats['ratings_dist'][rating]}" for rating in sorted(stats["ratings_dist"]))
    print(f"  {dist_str}")

def main():
    entries = parse_feedback_entries(FEEDBACK_FILE)
    stats = analyze_feedback(entries)
    print_analysis(stats)

if __name__ == "__main__":
    main()

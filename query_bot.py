import json
import joblib
import pandas as pd

# ================= PATHS =================
DATA_PATH = "data/input_data.json"   # single uploaded transcript
MODEL_PATH = "models/turn_importance_regressor.pkl"
# ========================================


# ---------- FEATURE ENGINEERING (MUST MATCH TRAINING) ----------
def build_features(df):
    X = pd.DataFrame()

    X["speaker_is_customer"] = (df["speaker"] == "Customer").astype(int)
    X["turn_position"] = df["turn_id"] / df["total_turns"]
    X["text_length"] = df["text"].str.split().str.len().clip(0, 60) / 60

    escalation_terms = [
        "manager", "supervisor", "complaint", "frustrated",
        "unacceptable", "angry", "escalate"
    ]

    X["escalation_keywords"] = df["text"].str.lower().apply(
        lambda t: sum(k in t for k in escalation_terms) / len(escalation_terms)
    )

    deflection_phrases = [
        "i understand", "let me check", "as per policy",
        "please wait", "bear with"
    ]

    X["agent_deflection"] = df.apply(
        lambda r: sum(p in r["text"].lower() for p in deflection_phrases)
        if r["speaker"] == "Agent" else 0,
        axis=1
    )

    X["question"] = df["text"].str.endswith("?").astype(int)

    return X


# ---------- LOAD MODEL ----------
def load_model():
    return joblib.load(MODEL_PATH)


# ---------- LOAD SINGLE CONVERSATION ----------
def load_single_conversation():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        transcripts = json.load(f)["transcripts"]

    if not transcripts:
        raise ValueError("No transcripts found in dataset")

    if len(transcripts) > 1:
        print("[INFO] Multiple transcripts found. Using the first one.")

    return transcripts[0]


# ---------- SCORE CONVERSATION ----------
def score_conversation(convo, model):
    rows = []

    for idx, turn in enumerate(convo["conversation"]):
        rows.append({
            "turn_id": idx,
            "speaker": turn["speaker"],
            "text": turn["text"],
            "total_turns": len(convo["conversation"])
        })

    df = pd.DataFrame(rows)
    X = build_features(df)

    df["importance_score"] = model.predict(X)
    return df.sort_values("importance_score", ascending=False)


# ---------- MAIN BOT ----------
def main():
    model = load_model()
    convo = load_single_conversation()

    print("\n=== CONVERSATION ANALYSIS ===")
    print(f"ID: {convo['transcript_id']}")
    print(f"Domain: {convo['domain']}")
    print(f"Intent: {convo['intent']}")
    print("=" * 70)

    for t in convo["conversation"]:
        print(f"{t['speaker']}: {t['text']}")

    scored_df = score_conversation(convo, model)

    print("\nAsk analytical questions about this conversation.")
    print("- why did escalation happen?")
    print("- which turn was most important?")
    print("- show evidence")
    print("Type 'exit' to quit.\n")

    while True:
        q = input("USER > ").strip().lower()

        if q in {"exit", "quit"}:
            break

        # WHY ESCALATION (WITH EVIDENCE)
        if "why" in q or "escalation" in q:
            print("\nBOT > Escalation analysis:")

            top = scored_df.iloc[0]
            print("\nPrimary contributing turn:")
            print(f"  Turn {int(top.turn_id)} ({top.speaker})")
            print(f"  Importance score: {top.importance_score:.3f}")
            print(f"  Text: {top.text}")

            print("\nSupporting evidence (top contributing turns):\n")
            for _, row in scored_df.head(3).iterrows():
                print(f"- Turn {int(row.turn_id)} ({row.speaker}) "
                      f"| Score={row.importance_score:.3f}")
                print(f"  {row.text}\n")

        # WHICH TURN
        elif "which" in q or "important" in q:
            top = scored_df.iloc[0]
            print("\nBOT > Most important turn:")
            print(f"  Turn {int(top.turn_id)} ({top.speaker})")
            print(f"  Score: {top.importance_score:.3f}")
            print(f"  Text: {top.text}\n")

        # SHOW EVIDENCE
        elif "evidence" in q or "show" in q:
            print("\nBOT > Top contributing turns:\n")
            for _, row in scored_df.head(3).iterrows():
                print(f"- Turn {int(row.turn_id)} ({row.speaker}) "
                      f"| Score={row.importance_score:.3f}")
                print(f"  {row.text}\n")

        else:
            print("\nBOT > Ask analytical questions about escalation or turn importance.\n")


if __name__ == "__main__":
    main()
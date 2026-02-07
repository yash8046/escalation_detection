import json
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

DATA_PATH = "data/Conversational_Transcript_Dataset.json"
OUTPUT_PATH = "models/turn_importance_regressor.pkl"


def build_features(df):
    X = pd.DataFrame()

    X["speaker_is_customer"] = (df["speaker"] == "Customer").astype(int)
    X["turn_position"] = df["turn_id"] / df["total_turns"]
    X["text_length"] = df["text"].str.split().str.len().clip(0, 60) / 60

    escalation_terms = [
        "manager", "supervisor", "complaint",
        "frustrated", "unacceptable", "angry", "escalate"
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


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        transcripts = json.load(f)["transcripts"]

    rows = []

    for convo in transcripts:
        total = len(convo["conversation"])
        has_escalation = int("escalation" in convo["intent"].lower())

        for i, turn in enumerate(convo["conversation"]):
            rows.append({
                "turn_id": i,
                "speaker": turn["speaker"],
                "text": turn["text"],
                "total_turns": total,
                "label": has_escalation
            })

    df = pd.DataFrame(rows)
    X = build_features(df)
    y = df["label"]

    model = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )

    model.fit(X, y)

    joblib.dump(model, OUTPUT_PATH)
    print(f"✅ Regressor saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

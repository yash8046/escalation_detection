Below is a **clean, professional `README.md`** you can directly place in your project root.
It is written **hackathon-ready**, **industry-style**, and exactly matches your `causal_system_core.py`.

---

# 🧠 Causal Turn Importance Analysis System

This project analyzes **customer–agent conversations** to identify **which dialogue turns most strongly contributed to escalation**.
It uses a **machine-learning regression model** to assign a **continuous importance score** to each turn and explains escalation using **evidence-based reasoning**.

---

## 📌 What This System Does

* Takes **one conversation transcript at a time**
* Scores **each turn** for causal importance
* Explains **why escalation happened**
* Shows **supporting evidence (top contributing turns)**
* Uses a **trained ML regression model**
* No randomness, no hardcoded answers

---

## 🧱 Project Structure

```
Hackathon-Pravaah/
│
├── causal_system_core.py        # Main analysis + query engine
├── models/
│   └── turn_importance_regressor.pkl
│
├── data/
│   └── input_data.json          # Single transcript input
│
├── README.md
└── requirements.txt (optional)
```

---

## 📂 Input Data Format

The system expects **exactly one transcript** inside `data/input_data.json`.

### Example `input_data.json`

```json
{
  "transcripts": [
    {
      "transcript_id": "1234-5678",
      "domain": "Insurance",
      "intent": "Escalation - Repeated Service Failures",
      "conversation": [
        {
          "speaker": "Agent",
          "text": "How can I help you today?"
        },
        {
          "speaker": "Customer",
          "text": "I've been trying to fix this for weeks."
        }
      ]
    }
  ]
}
```

⚠️ **Important rules**

* `"transcripts"` must be a list
* Only the **first transcript is used**
* Each turn must contain:

  * `speaker` (`Customer` or `Agent`)
  * `text`

---

## 🧪 Model Used

* **Type:** Regression model
* **Output:** Continuous importance score (0 → 1)
* **File:**

  ```
  models/turn_importance_regressor.pkl
  ```

The model predicts **how causally important each turn was** in driving escalation.

---

## ⚙️ Feature Signals Used

The regression model learns from:

| Feature             | Description                               |
| ------------------- | ----------------------------------------- |
| Speaker role        | Customer vs Agent                         |
| Turn position       | Where the turn occurs in the conversation |
| Text length         | Normalized verbosity                      |
| Escalation language | Frustration / complaint signals           |
| Agent deflection    | Delay or policy responses                 |
| Questions           | Escalation probing                        |

These features are **learned weights**, not rules.

---

## 📦 Required Libraries

Install dependencies using:

```bash
pip install pandas scikit-learn joblib
```

Optional (recommended):

```bash
pip install numpy
```

---

## ▶️ How to Run

From the project root:

```bash
python causal_system_core.py
```

---

## 💬 Supported Queries

Once the conversation is displayed, you can ask:

### 1️⃣ Why did escalation happen?

```
USER > why did escalation happen?
```

**Output:**

* Primary causal turn
* Importance score
* Supporting evidence (top contributing turns)

---

### 2️⃣ Which turn was most important?

```
USER > which turn was most important?
```

**Output:**

* Single highest-impact turn

---

### 3️⃣ Show evidence

```
USER > show evidence
```

**Output:**

* Top 3 contributing turns with scores

---

### 4️⃣ Exit

```
USER > exit
```

---

## 🧠 Interpretation Guide

* **Higher score = stronger causal contribution**
* Scores are **relative within the conversation**
* Evidence turns explain *why* escalation occurred, not just *that* it occurred

---

## 🚀 Why This Is Industry-Grade

* Regression (not classification)
* Evidence-based explanations
* No keyword-only logic
* Deterministic and reproducible
* Clean separation of model vs inference
* Ready for API / UI integration

---

## 🔜 Possible Extensions

* Replace feature engineering with **Transformer embeddings**
* Add **counterfactual reasoning**
* Add **no-escalation detection**
* Serve as **REST API**
* Plug into **call-center dashboards**

---

## 🏁 Summary

This system **does not guess escalation**.
It **learns causal patterns** from data and **explains them transparently**.

If you want:

* NLP-only version
* Hybrid NLP + regression
* Deep learning causal attention
* Pitch slide explanation

Just say the word.

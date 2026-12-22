import ollama
import json
import numpy as np


# TODO: Recall@k and p50 and p98


MODEL_NAME = "gemma4:latest"

PROMPT = """You are grading an answer against a reference answer.

Question: {q}
Reference answer: {ref}
Candidate answer: {ans}

Does the candidate give the same key facts as the reference?
- CORRECT: key facts match, nothing contradicting the reference.
- PARTIAL: some key facts match but important parts are missing or slightly off.
- WRONG: key facts are missing, contradicted, or the candidate says it doesn't know.

Reply with exactly one word: CORRECT, PARTIAL, or WRONG."""


def judge(q, ref, ans):
    r = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": PROMPT.format(q=q, ref=ref, ans=ans)}],
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 1000},
        think=False,
        keep_alive="30m",
    )
    return r["message"]["content"].upper()

def recallk():
    in_k_10 = 0
    for i in range(48):
        chunks = []
        inf = json.load(open(f"testing pipeline/cosine sim/chunks/chunks_{i}.json", encoding="utf-8"))
        for l in inf: chunks.append(l["chunk"])


        candidiates = json.load(open("testing pipeline/testing jsons/eval_candidates.json", encoding="utf-8"))
        for l in candidiates:
            if l["chunk"] in chunks:
                in_k_10 += 1
    print(f"Recall@k where k = 10 is: {in_k_10 / 47}")

def latency():
    retrival_time, gen_time, total_time = [], [], []

    with open("testing pipeline/cosine sim/cosine sim results/answers.json", "r", encoding="utf-8") as inf:
        file = json.load(inf)
        for l in file:
            retrival_time.append(l["time_taken_search"])
            gen_time.append(l["time_taken_ollama_output"])
            total_time.append(l["total_time_taken"])

    print(f"Retrival Time: \n p50 and p95: {np.percentile(retrival_time, [50, 95])}")
    print(f"Generation Time: \n p50 and p95: {np.percentile(gen_time, [50, 95])}")
    print(f"Total Time: \n p50 and p95: {np.percentile(total_time, [50, 95])}")

answers = json.load(open("testing pipeline/cosine sim/cosine sim results/answers.json", encoding="utf-8"))

scores = {"CORRECT": 1.0, "PARTIAL": 0.5, "WRONG": 0.0}
counts = {"CORRECT": 0, "PARTIAL": 0, "WRONG": 0}
verdicts = []

for line in answers:
    v = judge(line["question"], line["reference_answer"], line["actual_answer"])
    counts[v] += 1
    verdicts.append({"question": line["question"], "verdict": v})
    print(v, "|", line["question"])

n = len(verdicts)
print(counts)
print(f"answer quality = {sum(scores[v['verdict']] for v in verdicts) / n:.3f}")

json.dump(verdicts, open("testing pipeline/cosine sim/cosine sim results/verdicts.json", "w", encoding="utf-8"), indent=1)

recallk()
latency()
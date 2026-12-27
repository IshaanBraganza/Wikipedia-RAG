import ollama
import json
import numpy as np


MODEL_NAMES = ["gemma4:latest", "llama3.1:8b", "dolphin3:latest"]

PROMPT = """You are a strict grader. Compare the candidate answer to the reference answer.

Question: {q}
Reference answer: {ref}
Candidate answer: {ans}

Rules:
- The candidate must directly answer the question asked. If it only gives related or background information without answering the question, it is WRONG.
- Extra correct detail is fine only if the question is also answered.

Give a score from 0 to 10, where:
- 10: Fully correct. All key facts match, with nothing contradicting the reference.
- 7–9: Mostly correct. Key facts match, with only minor inaccuracies or missing details.
- 4–6: Partially correct. Some key facts match, but important details are missing or slightly inaccurate.
- 1–3: Mostly incorrect. Very few key facts match, or there are significant inaccuracies.
- 0: Completely wrong. Key facts are missing, contradicted, or the candidate says it doesn't know.

Reply with exactly one integer from 0 to 10. Do not include explanations, labels, or any other text."""


def judge(q, ref, ans, model_name):
    r = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": PROMPT.format(q=q, ref=ref, ans=ans)}],
        options={"temperature": 0, "num_ctx": 4096, "num_predict": 400},
        think=False,
        keep_alive="30m",
    )
    return r["message"]["content"].upper()

def recallk():
    with open("testing pipeline/testing jsons/eval_candidates.json", encoding="utf-8") as f:
        candidates = json.load(f)

    hits = 0
    for i, candidate in enumerate(candidates):
        try:
            with open(f"testing pipeline/cosine sim/chunks/chunks_{i}.json", encoding="utf-8") as f:
                retrieved = json.load(f)

            top_k_chunks = [item["chunk"] for item in retrieved]
            if candidate["chunk"] in top_k_chunks:
                hits += 1
        except Exception as e:
            print(f"ERROR: {e}")


    print(f"Recall@10 is: {hits / len(candidates):.4f}")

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

def get_verdict(model):
    answers = json.load(open("testing pipeline/cosine sim/cosine sim results/answers.json", encoding="utf-8"))

    counts = {"total_score": 0, "average_score": 0}
    verdicts = []

    for line in answers:
        v = judge(line["question"], line["reference_answer"], line["actual_answer"], model)
        counts["total_score"] += int(v)

        verdicts.append({"question": line["question"], "verdict": v})
        print(model, v, "|", line["question"])

    n = len(verdicts)
    average = counts["total_score"] / n if n else 0

    counts["average_score"] = average
    print(counts)
    print(f"answer quality = {average:.3f}/10")

    json.dump(verdicts, open(f"testing pipeline/cosine sim/cosine sim results/verdicts_model_{model}.json", "w", encoding="utf-8"), indent=1)

    return counts, average / 10

counts, answer_qualities = [], []

for m in MODEL_NAMES:
   count, answer_quality = get_verdict(m)
   counts.append(count)
   answer_qualities.append(answer_quality)

print(f"Counts: {counts}")
print(f"Answer Quality: {answer_qualities}")

recallk()
latency()


# Counts: [{'total_score': 1565, 'average_score': 5.670289855072464}, {'total_score': 1909, 'average_score': 6.916666666666667}, {'total_score': 2090, 'average_score': 7.572463768115942}]
# Answer Quality: [0.5670289855072463, 0.6916666666666667, 0.7572463768115942]

# Recall@10 is: 0.5036
# Retrival Time: 
#  p50 and p95: [70.40685175 84.22588348]
# Generation Time: 
#  p50 and p95: [17.62092781 30.25196272]
# Total Time: 
#  p50 and p95: [ 88.39752727 113.99681747]
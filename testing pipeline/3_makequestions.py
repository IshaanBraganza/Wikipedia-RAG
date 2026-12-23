import ollama
import json

MODEL_NAME = "gemma4:latest"
SYSTEM = (
    "You write exam questions from a passage. Return JSON with exactly two keys: "
    '"question" and "answer". The question must be self-contained, name its subject '
    "explicitly (never 'it' or 'the article'), be answerable using only the passage, "
    "and must not reuse phrases from the passage. The answer is short (1-2 sentences)."
)

def make_question(chunk):
    r = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Passage:\n{chunk}"},
            ],
            options={"temperature": 0.3, "repeat_penalty": 1.05, "num_ctx": 4096},
            keep_alive="30m",
            format="json"
        )
    
    qa = json.loads(r["message"]["content"])
    q, a = qa["question"].strip(), qa["answer"].strip()
    return q, a

def main_3(): 
    questions = []

    with open("eval_candidates.json", "r", encoding="utf-8") as infile:
        candidates = json.load(infile)

    for i, item in enumerate(candidates):
        q, a = make_question(item["chunk"])
        print(f"{i+1}/{len(candidates)} {item['article']}: {q}")
        questions.append({
            "type": "single", 
            "question": q, 
            "reference_answer": a, 
            "gold_article": item["article"], 
            "gold_chunk_ids": [[item["file"], item["line"]]]
            })

    with open("questions.json", "w", encoding="utf-8") as f:
        json.dump(questions, f, indent=1, ensure_ascii=False)

main_3()
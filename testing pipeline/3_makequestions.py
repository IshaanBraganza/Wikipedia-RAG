import ollama
import json
import random
import time

MODEL_NAME = "gemma4:latest"
SYSTEM = """You write test questions for a Wikipedia search system.

You will be given an article title, a passage and a style. Write ONE question that an ordinary person, who has never seen this passage, might type to find out something it says.

Rules:
- Name the subject clearly. Never write "the team", "the scientist", "this film" or "the song".
- Use everyday words. Don't copy phrases from the passage, except names.
- Ask about one main fact a curious person would care about, not a minor statistic.
- Keep it under 15 words.
- Never mention "the passage" or "the text".
- The passage alone must answer it.
- Write the question in the given style.
- Make sure to provide enough context (like year or place), but keep it human like.

Otherwise return only this JSON:
{"skip": false, "question": "...", "reference_answer": "one short sentence"}"""

STYLES = [
    "a full, plain question",
    "casual, all lowercase",
    "short, like a search query",
    "vague wording, but still naming the subject",
]

def make_question(title, chunk):
    r = ollama.chat(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Article title: {title}\nPassage: {chunk}\nStyle: {random.choice(STYLES)}"},
            ],
            options={"temperature": 0.3, "repeat_penalty": 1.05, "num_ctx": 4096},
            keep_alive="30m",
            format="json"
        )
    
    qa = json.loads(r["message"]["content"])
    if qa.get("skip"):
        return None
    q, a = qa["question"].strip(), qa["reference_answer"].strip()
    return q, a

def main_3(): 
    num_of_questions = 0
    questions = []

    with open("testing pipeline/testing jsons/eval_candidates.json", "r", encoding="utf-8") as infile:
        candidates = json.load(infile)

    for i, item in enumerate(candidates):
        num_of_questions += 1
        start = time.perf_counter()
        result = make_question(item["article"], item["chunk"])
        if result is None:
            print(f"{i+1}/{len(candidates)} {item['article']}: skipped")
            continue
        q, a = result
        print(f"{i+1}/{len(candidates)} {item['article']}: {q}")
        questions.append({
            "type": "single", 
            "question": q, 
            "reference_answer": a, 
            "gold_article": item["article"], 
            "gold_chunk_ids": [[item["file"], item["line"]]]
            })
        print(f"time taken: {time.perf_counter() - start}")

    with open("questions.json", "w", encoding="utf-8") as f:
        json.dump(questions, f, indent=1, ensure_ascii=False)
    print(num_of_questions)

main_3()
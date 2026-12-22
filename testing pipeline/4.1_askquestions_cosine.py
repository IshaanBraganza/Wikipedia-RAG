import os
import sys
import json
from sentence_transformers import SentenceTransformer
import time

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(parent_dir)

MODEL = SentenceTransformer('all-MiniLM-L6-v2')

import index_query

with open("testing pipeline/testing jsons/questions.json", "r", encoding="utf-8") as inf:
        questions = json.load(inf)

answers = []
all_start_time = time.perf_counter()
for idx, data in enumerate(questions):
        
        start_time = time.perf_counter()
        index_query.find_t10_chunks(MODEL.encode(data["question"], show_progress_bar=True).astype('float32'), True, idx)

        search_time_taken = time.perf_counter() - start_time

        print(f"Question number: {idx}")
        ans = index_query.stream_ai_response(data["question"], False)

        response_time_taken = time.perf_counter() - start_time - search_time_taken

        end_time = time.perf_counter()
        total_time_taken = end_time - start_time
        answers.append({
                    "question": data['question'], 
                    "reference_answer": data['reference_answer'],
                    "actual_answer": ans,
                    "total_time_taken": total_time_taken,
                    "time_taken_ollama_output": response_time_taken,
                    "time_taken_search": search_time_taken
                    })
        print(total_time_taken)

with open("testing pipeline/cosine sim/cosine sim results/answers.json", "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=1, ensure_ascii=False)

print(f"total time taken: {time.perf_counter() - all_start_time}")
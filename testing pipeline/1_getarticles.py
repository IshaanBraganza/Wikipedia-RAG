import json
from pathlib import Path
import random

random.seed(9876543)

def get_unique_article_names(folder: str, pattern: str = "*.jsonl") -> list[str]:
    seen = set()
    unique_names = []

    for path in sorted(Path(folder).glob(pattern)):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                name = record.get("article_name")
                if name is not None and name not in seen:
                    seen.add(name)
                    unique_names.append(name)
        print(path)

    return unique_names


def main_1():
    final_name_list = []
    file_nums = []

    
    folder = "chunks"
    names = get_unique_article_names(folder)

    print(f"Found {len(names)} unique articles\n")
    for _ in range(1000):
        num = random.randint(0, len(names) - 1)
        while num in file_nums:
            num = random.randint(0, len(names) - 1)
            print(f"{num} was in the list already!")
        file_nums.append(num)
    print("got 250 numbers")
    for v in file_nums:
        final_name_list.append(names[v])
    print(final_name_list)

main_1()
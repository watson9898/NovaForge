"""Execute na raiz com python -m evals.compare_rpm e Ollama local já ativo."""
import json
import math
import statistics
import time
import httpx
from nova_forge.normalizer import normalize_query_lexically
from nova_forge.router import try_fast_path


def run():
    rows = []
    with httpx.Client(base_url="http://127.0.0.1:11434", timeout=120, trust_env=False) as client:
        for rpm in [600, 1770, 1800, 750, 3000, 1230, 1470, 2250, 3600, 2850, 435]:
            prompt = f"Converta {rpm} rpm para Hz"
            start = time.perf_counter_ns()
            value = try_fast_path(normalize_query_lexically(prompt)).subtasks[0].result["value"]
            elapsed = (time.perf_counter_ns() - start) / 1e6
            body = dict(model="qwen2.5:3b", prompt=prompt, stream=False,
                        system="Responda apenas com o número decimal, sem unidade.",
                        options=dict(temperature=0, num_predict=32))
            start = time.perf_counter_ns()
            answer = client.post("/api/generate", json=body).raise_for_status().json()["response"].strip()
            latency = (time.perf_counter_ns() - start) / 1e6
            if rpm == 600:
                continue
            try:
                correct = math.isclose(float(answer.replace(",", ".")), rpm / 60)
            except ValueError:
                correct = False
            rows.append(dict(rpm=rpm, hz=rpm/60, nova=value, nova_ms=elapsed,
                             nova_ok=math.isclose(value, rpm/60), ollama=answer,
                             ollama_ms=latency, ollama_ok=correct))
    for k in ("nova", "ollama"):
        print(k, statistics.median(r[k+"_ms"] for r in rows), sum(r[k+"_ok"] for r in rows))
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()

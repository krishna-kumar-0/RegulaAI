
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

payload = {
    "model": "qwen2.5:3b",
    "prompt": (
        "Explain a regulatory compliance checklist "
        "in exactly 3 simple bullet points."
    ),
    "stream": False,
}

response = requests.post(
    OLLAMA_URL,
    json=payload,
    timeout=120,
)

response.raise_for_status()

result = response.json()

print("Model:", result["model"])
print("\nGenerated answer:\n")
print(result["response"])

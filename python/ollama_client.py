
import json
import os
import urllib.error
import urllib.request

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3")


def ask_ollama(prompt, timeout=300):

    # Ollama API address
    url = f"{OLLAMA_HOST}/api/generate"

    # Prepare the request data
    data = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    # Convert Python data into JSON bytes
    json_data = json.dumps(data).encode("utf-8")

    # Create the HTTP request
    request = urllib.request.Request(
        url,
        data=json_data,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        # Send the request and receive the response
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Could not connect to Ollama at {OLLAMA_HOST}. "
            "Make sure Ollama is running (ollama serve) and the model "
            f"'{OLLAMA_MODEL}' is pulled (ollama pull {OLLAMA_MODEL})."
        ) from error

    # Return the AI-generated response
    return result["response"]

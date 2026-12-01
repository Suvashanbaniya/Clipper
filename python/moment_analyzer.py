import json

from ollama_client import ask_ollama


def analyze_moments(transcript_path, video_duration, min_duration=30):

    # Load the transcript
    with open(transcript_path, "r", encoding="utf-8") as file:
        segments = json.load(file)

    # Prepare dialogue for Llama 3
    dialogue = ""

    for index, segment in enumerate(segments):
        dialogue += (
            f"[{index}] "
            f"({segment['start']:.2f}s - {segment['end']:.2f}s) "
            f"{segment['text']}\n"
        )

    # Give Llama 3 instructions
    prompt = f"""
You are an expert movie scene analyst.

Analyze the following movie dialogue and identify up to 5 potentially interesting moments.

Look for:
- Funny moments
- Emotional moments
- Dramatic moments
- Motivational moments
- Iconic dialogue

IMPORTANT RULES:
1. Only select moments supported by the dialogue.
2. Use exact segment numbers.
3. Start and end segment numbers must be continuous.
4. Do not invent dialogue or timestamps.
5. If no interesting moments exist, return an empty list.

Return ONLY valid JSON:

{{
    "moments": [
        {{
            "start_segment": 0,
            "end_segment": 5,
            "category": "funny",
            "reason": "Why this moment is interesting",
            "hook": "A short title for this moment"
        }}
    ]
}}

MOVIE DIALOGUE:
{dialogue}
"""

    # Send the transcript to Llama 3
    print("Llama 3 is analyzing the movie dialogue...")

    response = ask_ollama(prompt).strip()

    # Extract the JSON returned by Llama 3
    json_start = response.find("{")
    json_end = response.rfind("}")

    if json_start == -1 or json_end == -1:
        raise ValueError("Llama 3 did not return a JSON object.")

    json_text = response[json_start:json_end + 1]

    result = json.loads(json_text)

    selected_moments = []

    # Validate each selected moment
    for moment in result.get("moments", []):

        start_index = moment["start_segment"]
        end_index = moment["end_segment"]

        if not isinstance(start_index, int) or not isinstance(end_index, int):
            continue

        if start_index < 0 or end_index >= len(segments):
            continue

        if start_index > end_index:
            continue

        # Get timestamps from the transcript
        start_time = float(segments[start_index]["start"])
        end_time = float(segments[end_index]["end"])

        current_duration = end_time - start_time

        # Expand moments shorter than 30 seconds
        if current_duration < min_duration:

            extra_time = min_duration - current_duration

            start_time -= extra_time / 2
            end_time += extra_time / 2

            start_time = max(0, start_time)
            end_time = min(video_duration, end_time)

        # Skip moments that cannot reach the minimum duration
        if end_time - start_time < min_duration:
            print("Skipping moment: insufficient footage for a 30-second clip.")
            continue

        selected_moments.append({
            "start": start_time,
            "end": end_time,
            "category": moment.get("category", "general"),
            "reason": moment.get("reason", ""),
            "hook": moment.get("hook", "Interesting moment")
        })

    return selected_moments
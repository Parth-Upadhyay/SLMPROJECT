import re
import json

class TransformTool:
    """Utility for deterministic transformations required by benchmark tasks.
    Currently supports JSON cleanup: removes trailing commas before closing
    braces or brackets, producing valid JSON.
    """

    @staticmethod
    def apply(text: str) -> str:
        # Attempt to locate a JSON snippet in the input text
        # For simplicity, we treat the whole text as JSON if it starts with { or [
        json_text = text.strip()
        if not json_text.startswith('{') and not json_text.startswith('['):
            # No JSON detected; return original text
            return text
        # Remove trailing commas before } or ]
        cleaned = re.sub(r",\s*(?=[}\]])", "", json_text)
        # Validate that the result is parseable JSON; if not, fallback to original
        try:
            parsed = json.loads(cleaned)
            # Return a pretty-printed version to match expected output format
            return json.dumps(parsed, indent=2)
        except Exception:
            return text

import os
import requests
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
GEMINI_URL = 'https://generativelanguage.googleapis.com/v1/models/gemini-1.5-pro:generateContent'

def call_gemini(prompt):
    """
    Calls the Gemini LLM API with the given prompt and returns the generated response text.
    Returns an error string if the API key is missing or if the call fails.
    """
    if not GEMINI_API_KEY:
        return "[ERROR] Gemini API key not found. Please set GEMINI_API_KEY in your .env file."
    payload = {
        "contents": [{"parts": [{"text": prompt}]}]
    }
    headers = {"Content-Type": "application/json"}
    params = {"key": GEMINI_API_KEY}
    try:
        response = requests.post(GEMINI_URL, headers=headers, params=params, json=payload)
        if response.status_code == 200:
            return response.json()['candidates'][0]['content']['parts'][0]['text']
        else:
            return f"[ERROR] Gemini API call failed: {response.status_code} {response.text}"
    except Exception as e:
        return f"[ERROR] Gemini API call exception: {e}"

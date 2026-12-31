# cartoon-identifier

A small Flask web app that analyzes uploaded images (JPG, PNG, or WEBP, up to 12 MB) using Pillow and Google Gemini (`gemini-3.5-flash-lite`) to identify cartoon characters, scenes, clues, objects, and animation style.

## Features
- Upload JPG, PNG, or WEBP images up to 12 MB with live preview.
- In-memory image validation, EXIF orientation fix, resize (max 1024 px), and metadata/GPS stripping using Pillow.
- Structured JSON response validated with Pydantic (`google-genai`).
- API key loaded securely from `.env` on the backend only.
- Mobile-friendly, cartoon-themed UI.

## Setup on Windows

1. Create and activate a virtual environment:
   ```bat
   py -m venv .venv
   .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bat
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the project root with your Gemini API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
4. Run the app:
   ```bat
   python app.py
   ```
5. Open http://127.0.0.1:5000 in your browser.

> **Note:** If you are using Python 3.9.1 and see a `cryptography` DLL error (`PyCMethod_New`), either upgrade to Python 3.11+ or run `pip install cryptography==41.0.7`.

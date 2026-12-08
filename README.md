# 🧠 NoteForge AI

A **NotebookLM-inspired** study and content transformation web app built with **Streamlit** and the **Google Gemini API (`google-genai`)**.

Upload documents (`PDF`, `DOCX`, `TXT`, `MD`, `CSV`), paste web links or raw notes, and generate:
- **Summary & Study Notes** (downloadable as Markdown)
- **Interactive Flashcards**
- **Concept Graph** (Graphviz visual map of key ideas)
- **Audio Book** (narration script + downloadable `MP3` audio)
- **Video Book Storyboard** (scene-by-scene slides, visual cues, and voiceover audio)
- **Practice Quiz** (multiple-choice questions with instant explanations)

---

## Project Structure

```text
noteforge-ai/
├── app.py
├── requirements.txt
├── packages.txt      # Optional (recommended on Streamlit Cloud for Graphviz: `graphviz`)
└── README.md

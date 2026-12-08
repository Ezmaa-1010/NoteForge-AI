import io
import json
import re
import textwrap
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader
import docx
import requests

st.set_page_config(
    page_title="NoteForge AI — Smart Study & Media Studio",
    page_icon="🧠",
    layout="wide",
)

# --- Custom Styling ---
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        color: #6b7280;
        margin-bottom: 1.2rem;
    }
    .flashcard {
        border: 1px solid #d1d5db;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 14px;
        background-color: rgba(128, 128, 128, 0.06);
    }
    .slide-card {
        border-left: 4px solid #6366f1;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        background-color: rgba(99, 102, 241, 0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_api_key() -> str | None:
    if "GEMINI_API_KEY" in st.secrets and st.secrets["GEMINI_API_KEY"]:
        return st.secrets["GEMINI_API_KEY"]
    if "gemini_api_key" in st.session_state and st.session_state["gemini_api_key"]:
        return st.session_state["gemini_api_key"]
    return None


def get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def extract_text_from_uploaded_file(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.read()
    uploaded_file.seek(0)

    if name.endswith(".txt") or name.endswith(".md") or name.endswith(".csv"):
        return raw_bytes.decode("utf-8", errors="ignore")

    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(f"--- Page {idx} ---\n{txt}")
        return "\n\n".join(pages)

    if name.endswith(".docx"):
        doc = docx.Document(io.BytesIO(raw_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)

    return raw_bytes.decode("utf-8", errors="ignore")


def fetch_url_content(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; NoteForgeAI/1.0)"}
    resp = requests.get(url.strip(), headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    return text[:25000]


def clean_json_output(raw_text: str) -> str:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def clean_dot_output(raw_text: str) -> str:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:dot|graphviz)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def generate_summary(client: genai.Client, model: str, source_text: str, language: str, style: str) -> str:
    prompt = f"""
You are an expert study assistant inspired by NotebookLM.
Analyze the provided source material and create a clear, structured summary in {language}.
Style requested: {style}.

Include:
1. Executive Overview (3-5 lines)
2. Key Concepts & Takeaways (bullet points)
3. Important Terms / Definitions
4. Actionable Study Points

Source Material:
{source_text[:45000]}
"""
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text or "No summary generated."


def generate_flashcards(client: genai.Client, model: str, source_text: str, language: str, count: int) -> list[dict]:
    prompt = f"""
Create {count} high-value study flashcards from the source material in {language}.
Return ONLY valid JSON as a list of objects with keys "question", "answer", and "tag".
Do not include markdown code fences or extra commentary.

Source Material:
{source_text[:40000]}
"""
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    parsed = json.loads(clean_json_output(response.text or "[]"))
    return parsed if isinstance(parsed, list) else []


def generate_concept_graph_dot(client: genai.Client, model: str, source_text: str, language: str) -> str:
    prompt = f"""
Create a clean Graphviz DOT digraph representing the key concepts and relationships in the source material.
Use clear, concise node labels in {language}. Keep nodes to at most 14 nodes so the diagram stays readable.
Return ONLY valid DOT code starting with `digraph ConceptMap {{` and ending with `}}`.
Avoid special unescaped quotes inside labels.

Source Material:
{source_text[:35000]}
"""
    response = client.models.generate_content(model=model, contents=prompt)
    dot = clean_dot_output(response.text or "")
    if "digraph" not in dot:
        dot = 'digraph ConceptMap {\n  "Main Topic" -> "Key Idea 1";\n  "Main Topic" -> "Key Idea 2";\n}'
    return dot


def generate_audiobook_script(client: genai.Client, model: str, source_text: str, language: str, duration_style: str) -> str:
    prompt = f"""
Write an engaging, natural spoken-word audiobook / podcast-style explanation script based on the source material.
Language: {language}
Tone/Length: {duration_style}

Rules:
- Write for listening, not reading: use smooth transitions, clear phrasing, and no raw markdown symbols like ** or ## or bullet asterisks.
- Keep it under 450 words so audio generation stays fast and crisp.

Source Material:
{source_text[:35000]}
"""
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text or ""


def text_to_mp3_bytes(text: str, lang_code: str) -> bytes:
    clean_text = re.sub(r"[*#`>-]+", " ", (text or "")).strip()[:3000]
    if not clean_text:
        clean_text = "No narration available."
    try:
        tts = gTTS(text=clean_text, lang=lang_code)
    except Exception:
        tts = gTTS(text=clean_text, lang="en")
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


def render_slide_image(scene_num: int, title: str, bullets: list[str], visual_note: str) -> bytes:
    width, height = 1280, 720
    img = Image.new("RGB", (width, height), color=(18, 22, 38))
    draw = ImageDraw.Draw(img)

    # Top accent bar & card frame
    draw.rectangle([0, 0, width, 14], fill=(99, 102, 241))
    draw.rounded_rectangle([48, 44, width - 48, height - 44], radius=24, fill=(28, 34, 58), outline=(79, 70, 229), width=2)

    font = ImageFont.load_default()

    draw.text((84, 76), f"SCENE {scene_num}", fill=(165, 180, 252), font=font)
    wrapped_title = textwrap.fill(title or f"Scene {scene_num}", width=55)
    draw.text((84, 106), wrapped_title, fill=(255, 255, 255), font=font)

    y_cursor = 185
    for b in (bullets or [])[:4]:
        wrapped_b = textwrap.fill(f"• {b}", width=65)
        draw.text((96, y_cursor), wrapped_b, fill=(226, 232, 240), font=font)
        y_cursor += 75

    if visual_note:
        wrapped_v = textwrap.fill(f"Visual Cue: {visual_note}", width=75)
        draw.text((84, height - 110), wrapped_v, fill=(148, 163, 184), font=font)

    out = io.BytesIO()
    img.save(out, format="PNG")
    out.seek(0)
    return out.read()


def generate_videobook_slides(client: genai.Client, model: str, source_text: str, language: str, num_slides: int) -> list[dict]:
    prompt = f"""
Create a {num_slides}-scene Video Book storyboard from the source material in {language}.
Each scene will be shown as a visual slide with voiceover narration.
Return ONLY valid JSON as a list of objects with keys:
- "scene_title": short title
- "visual_prompt": visual description / layout note for the scene
- "on_screen_bullets": list of 2-3 short bullet strings
- "narration": 2-3 spoken sentences explaining the scene (plain text without markdown symbols)

Source Material:
{source_text[:35000]}
"""
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    parsed = json.loads(clean_json_output(response.text or "[]"))
    return parsed if isinstance(parsed, list) else []


def generate_quiz(client: genai.Client, model: str, source_text: str, language: str, num_q: int) -> list[dict]:
    prompt = f"""
Generate {num_q} multiple-choice study questions from the source material in {language}.
Return ONLY valid JSON as a list of objects with keys:
- "question": string
- "options": list of 4 option strings
- "answer_index": integer 0 to 3
- "explanation": brief explanation string

Source Material:
{source_text[:35000]}
"""
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    parsed = json.loads(clean_json_output(response.text or "[]"))
    return parsed if isinstance(parsed, list) else []


# --- Session State Initialization ---
for key, default in [
    ("combined_source", ""),
    ("summary_text", ""),
    ("flashcards", []),
    ("dot_graph", ""),
    ("audiobook_script", ""),
    ("audiobook_mp3", None),
    ("videobook_slides", []),
    ("videobook_scene_audios", []),
    ("videobook_full_mp3", None),
    ("quiz_items", []),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# --- Sidebar: API Key, Model & Language ---
with st.sidebar:
    st.title("⚙️ Settings")
    api_key = get_api_key()
    if not api_key:
        entered_key = st.text_input(
            "Google Gemini API Key",
            type="password",
            help="Get a key from Google AI Studio, or add GEMINI_API_KEY to Streamlit Secrets.",
        )
        if entered_key:
            st.session_state["gemini_api_key"] = entered_key
            api_key = entered_key
    else:
        st.success("Gemini API Key loaded")

    model_name = st.selectbox(
        "Gemini Model",
        options=["gemini-3.8-flash"],
        index=0,
    )

    language_tts_map = {
        "English": "en",
        "Urdu": "ur",
        "Roman Urdu": "hi",
        "Arabic": "ar",
        "Hindi": "hi",
        "Turkish": "tr",
        "French": "fr",
        "German": "de",
        "Spanish": "es",
        "Persian (Farsi)": "en",
        "Chinese (Simplified)": "zh-CN",
        "Japanese": "ja",
        "Korean": "ko",
        "Russian": "ru",
        "Portuguese": "pt",
        "Italian": "it",
        "Bengali": "bn",
        "Indonesian": "id",
        "Malay": "ms",
    }

    output_language = st.selectbox(
        "Output Language",
        options=list(language_tts_map.keys()),
        index=0,
    )

    tts_lang = language_tts_map.get(output_language, "en")

    st.divider()
    st.markdown("**Included Studio Modes:**")
    st.markdown("- 📄 Summary & Notes\n- 🃏 Flashcards\n- 🕸️ Concept Graph\n- 🎧 Audio Book (Full Voice MP3)\n- 🎬 Video Book (Slides + Voice)\n- 📝 Practice Quiz")


# --- Header ---
st.markdown('<div class="main-header">🧠 NoteForge AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">NotebookLM-inspired workspace — upload files or paste links & notes to generate summaries, flashcards, concept graphs, audio books, video books with voice, and quizzes.</div>',
    unsafe_allow_html=True,
)

# --- Source Input Section ---
st.subheader("1. Add Your Sources (Files, Links, or Notes)")
col_upload, col_links = st.columns([1, 1], gap="large")

collected_parts: list[str] = []

with col_upload:
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, MD, or CSV files",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        for uf in uploaded_files:
            extracted = extract_text_from_uploaded_file(uf)
            if extracted.strip():
                collected_parts.append(f"[FILE: {uf.name}]\n{extracted}")
        st.caption(f"Loaded {len(uploaded_files)} file(s).")

with col_links:
    links_raw = st.text_area(
        "Paste web links (one URL per line)",
        placeholder="https://example.com/article-1\nhttps://example.com/article-2",
        height=100,
    )
    pasted_notes = st.text_area(
        "Or paste raw text / lecture notes",
        placeholder="Paste your study notes, transcript, or article text here...",
        height=120,
    )

col_btn1, col_btn2 = st.columns([1, 4])
with col_btn1:
    build_source_btn = st.button("📥 Load Sources", type="primary", use_container_width=True)
with col_btn2:
    if st.session_state["combined_source"]:
        st.info(f"Active source buffer ready: **{len(st.session_state['combined_source']):,} characters**")

if build_source_btn:
    final_parts = list(collected_parts)

    if links_raw.strip():
        urls = [line.strip() for line in links_raw.splitlines() if line.strip()]
        for u in urls:
            try:
                page_txt = fetch_url_content(u)
                if page_txt:
                    final_parts.append(f"[LINK: {u}]\n{page_txt}")
                else:
                    st.warning(f"Could not extract readable text from: {u}")
            except Exception as exc:
                st.warning(f"Failed to fetch {u}: {exc}")

    if pasted_notes.strip():
        final_parts.append(f"[PASTED NOTES]\n{pasted_notes.strip()}")

    if not final_parts:
        st.error("Please upload at least one file, enter a valid URL, or paste some text first.")
    else:
        st.session_state["combined_source"] = "\n\n====================\n\n".join(final_parts)
        st.success(f"Sources combined ({len(st.session_state['combined_source']):,} characters). Choose a studio tab below!")

st.divider()

# --- Studio Tabs ---
st.subheader("2. Create From Your Sources")

if not api_key:
    st.warning("Please enter your **Google Gemini API Key** in the sidebar (or add `GEMINI_API_KEY` in Streamlit Secrets) to generate outputs.")

tabs = st.tabs([
    "📝 Summary",
    "🃏 Flashcards",
    "🕸️ Concept Graph",
    "🎧 Audio Book",
    "🎬 Video Book",
    "❓ Quiz",
])

source_ready = bool(st.session_state["combined_source"].strip())


def ensure_ready() -> bool:
    if not api_key:
        st.error("Missing Gemini API key. Add it in the sidebar first.")
        return False
    if not source_ready:
        st.error("No source content loaded yet. Upload a file, paste a link, or add notes above and click **Load Sources**.")
        return False
    return True


# --- Tab 1: Summary ---
with tabs[0]:
    c1, c2 = st.columns([2, 1])
    with c1:
        summary_style = st.selectbox(
            "Summary Format",
            ["Comprehensive Study Guide", "Quick Executive Brief", "Exam Revision Bullets"],
        )
    with c2:
        st.write("")
        st.write("")
        gen_sum = st.button("✨ Generate Summary", use_container_width=True)

    if gen_sum and ensure_ready():
        with st.spinner("Generating summary with Gemini..."):
            try:
                client = get_client(api_key)
                st.session_state["summary_text"] = generate_summary(
                    client, model_name, st.session_state["combined_source"], output_language, summary_style
                )
            except Exception as e:
                st.error(f"Error generating summary: {e}")

    if st.session_state["summary_text"]:
        st.markdown(st.session_state["summary_text"])
        st.download_button(
            "⬇️ Download Summary (.md)",
            data=st.session_state["summary_text"],
            file_name="noteforge_summary.md",
            mime="text/markdown",
        )


# --- Tab 2: Flashcards ---
with tabs[1]:
    fc_col1, fc_col2 = st.columns([2, 1])
    with fc_col1:
        fc_count = st.slider("Number of Flashcards", min_value=4, max_value=20, value=8)
    with fc_col2:
        st.write("")
        st.write("")
        gen_fc = st.button("🃏 Generate Flashcards", use_container_width=True)

    if gen_fc and ensure_ready():
        with st.spinner("Creating flashcards..."):
            try:
                client = get_client(api_key)
                st.session_state["flashcards"] = generate_flashcards(
                    client, model_name, st.session_state["combined_source"], output_language, fc_count
                )
            except Exception as e:
                st.error(f"Error generating flashcards: {e}")

    if st.session_state["flashcards"]:
        for idx, card in enumerate(st.session_state["flashcards"], start=1):
            q = card.get("question", "")
            a = card.get("answer", "")
            tag = card.get("tag", "Concept")
            st.markdown(
                f'<div class="flashcard"><strong>Card {idx} · {tag}</strong><br/><strong>Q:</strong> {q}</div>',
                unsafe_allow_html=True,
            )
            with st.expander(f"Reveal Answer #{idx}"):
                st.write(a)


# --- Tab 3: Concept Graph ---
with tabs[2]:
    st.write("Visualize key ideas and how they connect.")
    if st.button("🕸️ Generate Concept Graph"):
        if ensure_ready():
            with st.spinner("Building concept graph..."):
                try:
                    client = get_client(api_key)
                    st.session_state["dot_graph"] = generate_concept_graph_dot(
                        client, model_name, st.session_state["combined_source"], output_language
                    )
                except Exception as e:
                    st.error(f"Error generating concept graph: {e}")

    if st.session_state["dot_graph"]:
        try:
            st.graphviz_chart(st.session_state["dot_graph"], use_container_width=True)
        except Exception:
            st.info("Graphviz system renderer unavailable in this environment; showing DOT structure below:")
            st.code(st.session_state["dot_graph"], language="dot")

        with st.expander("View DOT Graph Source"):
            st.code(st.session_state["dot_graph"], language="dot")


# --- Tab 4: Audio Book ---
with tabs[3]:
    ab_col1, ab_col2 = st.columns([2, 1])
    with ab_col1:
        ab_style = st.selectbox(
            "Audio Book Style",
            ["Conversational Overview (2-3 min)", "Deep-Dive Tutor Walkthrough", "Fast Key Takeaways"],
        )
    with ab_col2:
        st.write("")
        st.write("")
        gen_ab = st.button("🎧 Generate Audio Book", use_container_width=True)

    if gen_ab and ensure_ready():
        with st.spinner("Writing narration script & synthesizing full voice MP3..."):
            try:
                client = get_client(api_key)
                script = generate_audiobook_script(
                    client, model_name, st.session_state["combined_source"], output_language, ab_style
                )
                st.session_state["audiobook_script"] = script
                st.session_state["audiobook_mp3"] = text_to_mp3_bytes(script, tts_lang)
            except Exception as e:
                st.error(f"Error generating audio book: {e}")

    if st.session_state["audiobook_mp3"]:
        st.markdown("### 🔊 Full Audio Book Voice")
        st.audio(st.session_state["audiobook_mp3"], format="audio/mp3")
        st.download_button(
            "⬇️ Download Audio Book (.mp3)",
            data=st.session_state["audiobook_mp3"],
            file_name="noteforge_audiobook.mp3",
            mime="audio/mpeg",
        )
    if st.session_state["audiobook_script"]:
        with st.expander("Read Audio Book Script"):
            st.write(st.session_state["audiobook_script"])


# --- Tab 5: Video Book ---
with tabs[4]:
    vb_col1, vb_col2 = st.columns([2, 1])
    with vb_col1:
        num_slides = st.slider("Number of Video Book Scenes", min_value=3, max_value=8, value=5)
    with vb_col2:
        st.write("")
        st.write("")
        gen_vb = st.button("🎬 Generate Video Book", use_container_width=True)

    if gen_vb and ensure_ready():
        with st.spinner("Creating Video Book slides & generating voiceovers..."):
            try:
                client = get_client(api_key)
                slides = generate_videobook_slides(
                    client, model_name, st.session_state["combined_source"], output_language, num_slides
                )
                scene_audios = []
                full_script_parts = []
                for idx, slide in enumerate(slides, start=1):
                    title = slide.get("scene_title", f"Scene {idx}")
                    narration = (slide.get("narration", "") or "").strip()
                    full_script_parts.append(f"{title}. {narration}")
                    scene_audios.append(text_to_mp3_bytes(narration or title, tts_lang))

                full_narration = " ".join(full_script_parts).strip()
                st.session_state["videobook_slides"] = slides
                st.session_state["videobook_scene_audios"] = scene_audios
                st.session_state["videobook_full_mp3"] = text_to_mp3_bytes(full_narration, tts_lang)
            except Exception as e:
                st.error(f"Error generating video book: {e}")

    if st.session_state["videobook_full_mp3"]:
        st.markdown("### 🎙️ Complete Video Book Voiceover")
        st.audio(st.session_state["videobook_full_mp3"], format="audio/mp3")
        st.download_button(
            "⬇️ Download Full Video Voiceover (.mp3)",
            data=st.session_state["videobook_full_mp3"],
            file_name="noteforge_videobook_voice.mp3",
            mime="audio/mpeg",
        )
        st.divider()

    if st.session_state["videobook_slides"]:
        scene_audios = st.session_state.get("videobook_scene_audios", [])
        for idx, slide in enumerate(st.session_state["videobook_slides"], start=1):
            title = slide.get("scene_title", f"Scene {idx}")
            visual = slide.get("visual_prompt", "")
            bullets = slide.get("on_screen_bullets", [])
            narration = slide.get("narration", "")

            st.markdown(
                f"""
                <div class="slide-card">
                    <h4>Scene {idx}: {title}</h4>
                    <p><strong>Visual Direction:</strong> {visual}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            slide_img = render_slide_image(idx, title, bullets, visual)
            st.image(slide_img, use_container_width=True)

            if bullets:
                for b in bullets:
                    st.markdown(f"- {b}")
            if narration:
                st.markdown(f"**Voiceover Script:** {narration}")

            if idx - 1 < len(scene_audios) and scene_audios[idx - 1]:
                st.audio(scene_audios[idx - 1], format="audio/mp3")
            st.divider()


# --- Tab 6: Quiz ---
with tabs[5]:
    q_col1, q_col2 = st.columns([2, 1])
    with q_col1:
        num_q = st.slider("Number of Quiz Questions", min_value=3, max_value=12, value=5)
    with q_col2:
        st.write("")
        st.write("")
        gen_q = st.button("❓ Generate Quiz", use_container_width=True)

    if gen_q and ensure_ready():
        with st.spinner("Generating practice quiz..."):
            try:
                client = get_client(api_key)
                st.session_state["quiz_items"] = generate_quiz(
                    client, model_name, st.session_state["combined_source"], output_language, num_q
                )
            except Exception as e:
                st.error(f"Error generating quiz: {e}")

    if st.session_state["quiz_items"]:
        for i, item in enumerate(st.session_state["quiz_items"], start=1):
            q_text = item.get("question", "")
            options = item.get("options", [])
            ans_idx = item.get("answer_index", 0)
            explanation = item.get("explanation", "")

            st.markdown(f"**Q{i}. {q_text}**")
            choice = st.radio(
                f"Select an option for Q{i}:",
                options=options,
                key=f"quiz_q_{i}",
                index=None,
            )
            if choice is not None:
                correct_ans = options[ans_idx] if 0 <= ans_idx < len(options) else ""
                if choice == correct_ans:
                    st.success(f"Correct! {explanation}")
                else:
                    st.error(f"Not quite. Correct answer: **{correct_ans}** — {explanation}")
            st.divider()

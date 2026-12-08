import io
import json
import math
import os
import re
import subprocess
import tempfile
import textwrap
import time
import streamlit as st
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from gtts import gTTS
import imageio_ffmpeg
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


def call_gemini_with_retry(
    client: genai.Client,
    model: str,
    contents: str,
    config: types.GenerateContentConfig | None = None,
    max_retries: int = 3,
):
    last_error = None
    for attempt in range(max_retries):
        try:
            if config is not None:
                return client.models.generate_content(model=model, contents=contents, config=config)
            return client.models.generate_content(model=model, contents=contents)
        except Exception as exc:
            last_error = exc
            err_str = str(exc)
            is_transient = (
                "503" in err_str
                or "UNAVAILABLE" in err_str
                or "429" in err_str
                or "RESOURCE_EXHAUSTED" in err_str
            )
            if is_transient and attempt < max_retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    raise last_error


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
    response = call_gemini_with_retry(client, model=model, contents=prompt)
    return response.text or "No summary generated."


def generate_flashcards(client: genai.Client, model: str, source_text: str, language: str, count: int) -> list[dict]:
    prompt = f"""
Create {count} high-value study flashcards from the source material in {language}.
Return ONLY valid JSON as a list of objects with keys "question", "answer", and "tag".
Do not include markdown code fences or extra commentary.

Source Material:
{source_text[:40000]}
"""
    response = call_gemini_with_retry(
        client,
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
    response = call_gemini_with_retry(client, model=model, contents=prompt)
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
    response = call_gemini_with_retry(client, model=model, contents=prompt)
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


def get_audio_duration_seconds(ffmpeg_exe: str, audio_path: str) -> float:
    proc = subprocess.run(
        [ffmpeg_exe, "-i", audio_path],
        stderr=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if match:
        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        total = hours * 3600 + minutes * 60 + seconds
        return max(total, 2.0)
    return 5.0


def _load_font(size: int):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_animated_scene_frame(
    scene_num: int,
    total_scenes: int,
    title: str,
    bullets: list[str],
    visual_note: str,
    progress_ratio: float,
) -> Image.Image:
    width, height = 1280, 720
    canvas = Image.new("RGB", (width, height), color=(15, 20, 36))
    draw = ImageDraw.Draw(canvas)

    # Subtle animated accent circles / motion orbs
    t = max(0.0, min(1.0, progress_ratio))
    orb_x = int(180 + math.sin(t * math.pi) * 140)
    orb_y = int(140 + math.cos(t * math.pi * 2) * 35)
    draw.ellipse([orb_x - 160, orb_y - 160, orb_x + 160, orb_y + 160], fill=(38, 46, 86))

    orb2_x = int(1060 - math.cos(t * math.pi) * 120)
    orb2_y = int(540 + math.sin(t * math.pi * 2) * 30)
    draw.ellipse([orb2_x - 190, orb2_y - 190, orb2_x + 190, orb2_y + 190], fill=(26, 54, 78))

    # Main card with gentle zoom/pan motion
    zoom = 1.0 + 0.025 * math.sin(t * math.pi)
    margin_x = int(56 / zoom)
    margin_y = int(48 / zoom)
    draw.rounded_rectangle(
        [margin_x, margin_y, width - margin_x, height - margin_y],
        radius=26,
        fill=(24, 30, 52),
        outline=(99, 102, 241),
        width=3,
    )

    badge_font = _load_font(20)
    title_font = _load_font(38)
    body_font = _load_font(26)
    note_font = _load_font(20)

    # Top scene pill & progress bar
    draw.text((88, 76), f"SCENE {scene_num} OF {total_scenes}", fill=(165, 180, 252), font=badge_font)

    bar_x0, bar_y0, bar_x1, bar_y1 = 88, 112, width - 88, 122
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=5, fill=(51, 65, 85))
    fill_w = max(12, int((bar_x1 - bar_x0) * t))
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x0 + fill_w, bar_y1], radius=5, fill=(99, 102, 241))

    # Scene title
    wrapped_title = textwrap.fill(title or f"Scene {scene_num}", width=42)
    draw.text((88, 145), wrapped_title, fill=(255, 255, 255), font=title_font)

    # Progressive reveal of bullet points
    y_cursor = 255
    clean_bullets = [b for b in (bullets or []) if str(b).strip()][:4]
    visible_count = max(1, min(len(clean_bullets), int(t * (len(clean_bullets) + 0.6)) + 1))

    for idx_b, b in enumerate(clean_bullets):
        if idx_b >= visible_count:
            break
        wrapped_b = textwrap.fill(f"• {b}", width=58)
        draw.text((104, y_cursor), wrapped_b, fill=(226, 232, 240), font=body_font)
        y_cursor += 82

    if visual_note:
        wrapped_v = textwrap.fill(f"Visual Focus: {visual_note}", width=76)
        draw.text((88, height - 96), wrapped_v, fill=(148, 163, 184), font=note_font)

    return canvas


def build_animated_videobook_mp4(slides: list[dict], tts_lang: str, fps: int = 8) -> bytes:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    with tempfile.TemporaryDirectory() as tmpdir:
        segment_mp4s: list[str] = []
        total_scenes = len(slides)

        for idx, slide in enumerate(slides, start=1):
            title = slide.get("scene_title", f"Scene {idx}")
            visual = slide.get("visual_prompt", "")
            bullets = slide.get("on_screen_bullets", [])
            narration = (slide.get("narration", "") or "").strip() or title

            # 1. Generate scene narration MP3
            mp3_bytes = text_to_mp3_bytes(f"{title}. {narration}", tts_lang)
            scene_mp3_path = os.path.join(tmpdir, f"scene_{idx}.mp3")
            with open(scene_mp3_path, "wb") as f:
                f.write(mp3_bytes)

            duration = get_audio_duration_seconds(ffmpeg_exe, scene_mp3_path)
            num_frames = max(fps * 2, int(math.ceil(duration * fps)))

            # 2. Write animated frames to a raw video pipe via ffmpeg
            silent_scene_mp4 = os.path.join(tmpdir, f"silent_{idx}.mp4")
            vid_proc = subprocess.Popen(
                [
                    ffmpeg_exe,
                    "-y",
                    "-f", "image2pipe",
                    "-vcodec", "png",
                    "-r", str(fps),
                    "-i", "-",
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-preset", "ultrafast",
                    silent_scene_mp4,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            for frame_i in range(num_frames):
                ratio = frame_i / max(1, num_frames - 1)
                frame_img = make_animated_scene_frame(
                    scene_num=idx,
                    total_scenes=total_scenes,
                    title=title,
                    bullets=bullets,
                    visual_note=visual,
                    progress_ratio=ratio,
                )
                buf = io.BytesIO()
                frame_img.save(buf, format="PNG")
                vid_proc.stdin.write(buf.getvalue())

            vid_proc.stdin.close()
            vid_out, vid_err = vid_proc.communicate()
            if vid_proc.returncode != 0:
                raise RuntimeError(f"Frame encoding failed on scene {idx}: {vid_err.decode('utf-8', errors='ignore')}")

            # 3. Combine silent animated scene + voiceover MP3
            muxed_scene_mp4 = os.path.join(tmpdir, f"muxed_{idx}.mp4")
            mux_proc = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i", silent_scene_mp4,
                    "-i", scene_mp3_path,
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-b:a", "128k",
                    "-shortest",
                    muxed_scene_mp4,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if mux_proc.returncode != 0:
                raise RuntimeError(f"Audio muxing failed on scene {idx}: {mux_proc.stderr.decode('utf-8', errors='ignore')}")

            segment_mp4s.append(muxed_scene_mp4)

        # 4. Concatenate all scene MP4s into one continuous Video Book MP4
        concat_list_path = os.path.join(tmpdir, "inputs.txt")
        with open(concat_list_path, "w", encoding="utf-8") as lf:
            for p in segment_mp4s:
                safe_p = p.replace("'", "'\\''")
                lf.write(f"file '{safe_p}'\n")

        final_mp4_path = os.path.join(tmpdir, "noteforge_videobook.mp4")
        concat_proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-f", "concat",
                "-safe", "0",
                "-i", concat_list_path,
                "-c", "copy",
                final_mp4_path,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if concat_proc.returncode != 0:
            # Re-encode fallback if stream copy concat fails
            reenc_proc = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-f", "concat",
                    "-safe", "0",
                    "-i", concat_list_path,
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-preset", "ultrafast",
                    "-c:a", "aac",
                    final_mp4_path,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if reenc_proc.returncode != 0:
                raise RuntimeError(f"Video concatenation failed: {reenc_proc.stderr.decode('utf-8', errors='ignore')}")

        with open(final_mp4_path, "rb") as vf:
            return vf.read()


def generate_videobook_slides(client: genai.Client, model: str, source_text: str, language: str, num_slides: int) -> list[dict]:
    prompt = f"""
Create a {num_slides}-scene Video Book storyboard from the source material in {language}.
Each scene will be rendered into a continuous animated video with voiceover narration.
Return ONLY valid JSON as a list of objects with keys:
- "scene_title": short title
- "visual_prompt": visual description / layout note for the scene
- "on_screen_bullets": list of 2-3 short bullet strings
- "narration": 2-3 spoken sentences explaining the scene (plain text without markdown symbols)

Source Material:
{source_text[:30000]}
"""
    response = call_gemini_with_retry(
        client,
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
    response = call_gemini_with_retry(
        client,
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
    ("videobook_mp4", None),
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
    st.markdown(
        "- 📄 Summary & Notes\n"
        "- 🃏 Flashcards\n"
        "- 🕸️ Concept Graph\n"
        "- 🎧 Audio Book (Full Voice MP3)\n"
        "- 🎬 Video Book (Single Animated MP4 + Voice)\n"
        "- 📝 Practice Quiz"
    )


# --- Header ---
st.markdown('<div class="main-header">🧠 NoteForge AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">NotebookLM-inspired workspace — upload files or paste links & notes to generate summaries, flashcards, concept graphs, audio books, continuous animated video books with voice, and quizzes.</div>',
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
        num_slides = st.slider("Number of Video Book Scenes", min_value=3, max_value=6, value=4)
    with vb_col2:
        st.write("")
        st.write("")
        gen_vb = st.button("🎬 Generate Animated Video Book", use_container_width=True)

    if gen_vb and ensure_ready():
        with st.spinner("Generating storyboard, animating scenes, and rendering full MP4 video with voiceover..."):
            try:
                client = get_client(api_key)
                slides = generate_videobook_slides(
                    client, model_name, st.session_state["combined_source"], output_language, num_slides
                )
                mp4_bytes = build_animated_videobook_mp4(slides, tts_lang=tts_lang, fps=8)
                st.session_state["videobook_slides"] = slides
                st.session_state["videobook_mp4"] = mp4_bytes
            except Exception as e:
                st.error(f"Error generating video book: {e}")

    if st.session_state["videobook_mp4"]:
        st.markdown("### 🎬 Complete Animated Video Book")
        st.video(st.session_state["videobook_mp4"], format="video/mp4")
        st.download_button(
            "⬇️ Download Animated Video Book (.mp4)",
            data=st.session_state["videobook_mp4"],
            file_name="noteforge_videobook.mp4",
            mime="video/mp4",
        )

    if st.session_state["videobook_slides"]:
        with st.expander("View Scene Breakdown & Narration Script"):
            for idx, slide in enumerate(st.session_state["videobook_slides"], start=1):
                st.markdown(f"**Scene {idx}: {slide.get('scene_title', '')}**")
                for b in slide.get("on_screen_bullets", []):
                    st.markdown(f"- {b}")
                st.markdown(f"*Narration:* {slide.get('narration', '')}")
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

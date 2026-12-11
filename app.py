"""AI Resume Assistant - a Streamlit app powered by the OpenRouter API."""

import json
import re
from html import escape

import requests
import streamlit as st
from docx import Document
from pypdf import PdfReader

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Resume Assistant",
    page_icon="📄",
    layout="wide",
)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openrouter/free"  # OpenRouter picks a free model for you
MAX_CHARS = 12000  # keeps prompts small so free models respond faster

# ----------------------------------------------------------------------------
# Look and feel (CSS)
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=Sora:wght@600;700;800&display=swap');

.stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp textarea, .stApp button {
    font-family: 'Manrope', sans-serif;
}
.stApp h1, .stApp h2, .stApp h3 {
    font-family: 'Sora', sans-serif;
    letter-spacing: -0.02em;
}
.block-container { padding-top: 2rem; max-width: 1150px; }

/* Hero banner */
.hero {
    background: linear-gradient(125deg, #2E2A8F 0%, #4F46E5 50%, #0EA5E9 100%);
    border-radius: 22px;
    padding: 2.4rem 2.2rem;
    margin-bottom: 1.6rem;
    box-shadow: 0 18px 40px -18px rgba(79, 70, 229, 0.65);
}
.hero h1 {
    font-family: 'Sora', sans-serif;
    color: #ffffff !important;
    font-size: 2.5rem;
    font-weight: 800;
    margin: 0 0 0.6rem 0;
    padding: 0;
}
.hero p {
    color: rgba(255, 255, 255, 0.9) !important;
    font-size: 1.05rem;
    line-height: 1.6;
    max-width: 640px;
    margin: 0;
}

/* Result cards and chips (work in light and dark mode) */
.grid3 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 1rem;
    margin: 1.2rem 0;
}
.card {
    border: 1px solid rgba(127, 127, 127, 0.28);
    background: rgba(127, 127, 127, 0.07);
    border-radius: 16px;
    padding: 1.1rem 1.25rem;
}
.card h4 {
    font-family: 'Sora', sans-serif;
    font-size: 1rem;
    margin: 0 0 0.7rem 0;
}
.card ul { margin: 0; padding-left: 1.1rem; }
.card li { margin-bottom: 0.45rem; line-height: 1.5; }
.chip {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    margin: 0 0.35rem 0.45rem 0;
    border-radius: 999px;
    background: rgba(79, 70, 229, 0.14);
    border: 1px solid rgba(79, 70, 229, 0.4);
    font-size: 0.85rem;
    font-weight: 600;
}

/* Score ring */
.ring-wrap { position: relative; width: 170px; height: 170px; margin: 0 auto; }
.ring {
    width: 100%;
    height: 100%;
    border-radius: 50%;
    -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 16px), #000 calc(100% - 15px));
    mask: radial-gradient(farthest-side, transparent calc(100% - 16px), #000 calc(100% - 15px));
}
.ring-num {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    font-family: 'Sora', sans-serif;
    font-size: 2.7rem;
    font-weight: 800;
    line-height: 1;
}
.ring-num span { font-size: 0.8rem; font-weight: 600; opacity: 0.65; margin-top: 0.35rem; }

/* Buttons and tabs */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(120deg, #4F46E5, #0EA5E9);
    border: none;
    border-radius: 12px;
    padding: 0.6rem 1.5rem;
    font-weight: 700;
    transition: filter 0.15s ease;
}
.stButton > button p, .stDownloadButton > button p { color: #ffffff !important; font-weight: 700; }
.stButton > button:hover, .stDownloadButton > button:hover { filter: brightness(1.1); border: none; }
.stTabs [data-baseweb="tab"] { font-weight: 700; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------


def render_html(markup: str) -> None:
    """Show HTML. Lines are stripped so Markdown never turns it into a code block."""
    flat = "".join(line.strip() for line in markup.splitlines())
    st.markdown(flat, unsafe_allow_html=True)


def get_secret_key() -> str:
    """Read the API key from Streamlit secrets (used after deployment)."""
    try:
        return st.secrets["OPENROUTER_API_KEY"]
    except Exception:
        return ""


def read_resume(file) -> str:
    """Pull plain text out of an uploaded PDF, DOCX or TXT file."""
    name = file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(file)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    if name.endswith(".docx"):
        document = Document(file)
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    return file.getvalue().decode("utf-8", errors="ignore")


def ask_ai(api_key, model, system_prompt, user_prompt, temperature=0.4) -> str:
    """Send one request to OpenRouter and return the reply text."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://streamlit.io",
        "X-Title": "AI Resume Assistant",
    }
    body = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    try:
        response = requests.post(OPENROUTER_URL, headers=headers, json=body, timeout=120)
    except requests.exceptions.RequestException as exc:
        raise RuntimeError(f"Could not reach OpenRouter: {exc}") from exc

    if response.status_code == 401:
        raise RuntimeError("OpenRouter rejected the API key. Check that you pasted the full key.")
    if response.status_code == 429:
        raise RuntimeError("Rate limit reached. Free models have limits, so wait a minute and try again.")
    if response.status_code != 200:
        raise RuntimeError(f"OpenRouter error {response.status_code}: {response.text[:300]}")

    data = response.json()
    if "error" in data:
        message = data["error"].get("message", "Unknown error") if isinstance(data["error"], dict) else data["error"]
        raise RuntimeError(f"OpenRouter error: {message}")

    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("OpenRouter sent an unexpected reply. Try again.")

    # Some reasoning models add <think>...</think> notes; hide them.
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    if not text:
        raise RuntimeError("The model sent an empty answer. Try again; the free router may pick another model.")
    return text


def parse_json(text: str):
    """Find the first JSON object in the AI reply. Returns None if it fails."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def as_list(value) -> list:
    """Make sure a value from the AI is a list of strings."""
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str) and value.strip():
        return [value]
    return []


def card(title: str, items: list) -> str:
    rows = "".join(f"<li>{escape(item)}</li>" for item in items) or "<li>Nothing to show.</li>"
    return f'<div class="card"><h4>{escape(title)}</h4><ul>{rows}</ul></div>'


def score_ring(score: int) -> str:
    score = max(0, min(100, score))
    if score >= 75:
        color = "#10B981"  # green
    elif score >= 50:
        color = "#F59E0B"  # amber
    else:
        color = "#EF4444"  # red
    degrees = score * 3.6
    return (
        '<div class="ring-wrap">'
        f'<div class="ring" style="background: conic-gradient({color} 0deg {degrees}deg, '
        f'rgba(127,127,127,0.22) {degrees}deg 360deg);"></div>'
        f'<div class="ring-num">{score}<span>out of 100</span></div>'
        "</div>"
    )


def show_analysis(raw: str) -> None:
    data = parse_json(raw)
    if not data:
        st.warning("The AI did not send a structured result, so here is its raw answer:")
        st.markdown(raw)
        return

    try:
        score = int(float(data.get("score", 0)))
    except (TypeError, ValueError):
        score = 0

    left, right = st.columns([1, 2], vertical_alignment="center", gap="large")
    with left:
        render_html(score_ring(score))
    with right:
        st.markdown("### Verdict")
        st.write(data.get("summary", ""))

    keywords = as_list(data.get("missing_keywords"))
    chips = "".join(f'<span class="chip">{escape(k)}</span>' for k in keywords) or "None found."
    render_html(
        '<div class="grid3">'
        + card("Strengths", as_list(data.get("strengths")))
        + card("Gaps to fix", as_list(data.get("gaps")))
        + f'<div class="card"><h4>Missing keywords</h4>{chips}</div>'
        + "</div>"
    )
    render_html(card("Quick wins to do today", as_list(data.get("quick_wins"))))


def show_text_result(key: str, filename: str) -> None:
    result = st.session_state.results.get(key)
    if result:
        with st.container(border=True):
            st.markdown(result)
        st.download_button(
            "Download result",
            data=result,
            file_name=filename,
            mime="text/plain",
            key=f"download_{key}",
        )


# ----------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------
ANALYZE_SYSTEM = (
    "You are a senior recruiter and ATS (applicant tracking system) expert. "
    "Be honest, specific and constructive. "
    "Reply with valid JSON only: no markdown fences and no extra text."
)

ANALYZE_SCHEMA = """Return JSON with exactly these keys:
{
  "score": <integer from 0 to 100: how well the resume matches the job, or the overall resume quality if no job description is given>,
  "summary": "<2-3 sentence verdict>",
  "strengths": ["<3 to 5 items>"],
  "gaps": ["<3 to 5 items>"],
  "missing_keywords": ["<up to 10 important keywords from the job description that the resume lacks>"],
  "quick_wins": ["<3 to 5 concrete edits to make today>"]
}"""

WRITER_SYSTEM = (
    "You are a professional resume and career writer. "
    "Never invent employers, job titles, dates, degrees, skills or numbers. "
    "Use only facts found in the resume. "
    "When a number would make a point stronger, insert a placeholder such as [X%] or [number] "
    "so the person can fill in the real figure."
)

INTERVIEW_SYSTEM = (
    "You are an experienced interviewer and career coach. "
    "Base every answer outline on facts found in the resume. Never invent experience."
)


def job_block(job_text: str) -> str:
    if job_text:
        return f"JOB DESCRIPTION:\n{job_text}"
    return "No job description was provided, so give general advice."


# ----------------------------------------------------------------------------
# Sidebar: settings
# ----------------------------------------------------------------------------
if "results" not in st.session_state:
    st.session_state.results = {}

with st.sidebar:
    st.markdown("### Settings")

    secret_key = get_secret_key()
    if secret_key:
        api_key = secret_key
        st.success("API key loaded from secrets")
    else:
        api_key = st.text_input(
            "OpenRouter API key",
            type="password",
            placeholder="sk-or-v1-...",
            help="Paste your key here when running on your own computer.",
        )
        st.caption("Get a free key at [openrouter.ai/keys](https://openrouter.ai/keys)")

    model = st.text_input(
        "Model",
        value=DEFAULT_MODEL,
        help="Keep openrouter/free to let OpenRouter choose a free model, "
        "or paste any model ID from openrouter.ai/models.",
    )

    st.divider()
    st.caption(
        "Free models can log what you send. Remove your phone number, home address "
        "and ID numbers before pasting your resume."
    )

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
render_html(
    """
    <div class="hero">
        <h1>AI Resume Assistant</h1>
        <p>Add your resume and a job posting. Get a match score, stronger bullet points,
        a tailored cover letter and interview practice in a few clicks.</p>
    </div>
    """
)

# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
col_resume, col_job = st.columns(2, gap="large")

with col_resume:
    st.subheader("Your resume")
    uploaded = st.file_uploader("Upload a PDF, DOCX or TXT file", type=["pdf", "docx", "txt"])
    pasted = st.text_area("Or paste your resume text", height=150, placeholder="Paste your resume here...")

with col_job:
    st.subheader("Job description")
    job_text = st.text_area(
        "Paste the job posting (optional, but it makes results much better)",
        height=330,
        placeholder="Paste the job posting here...",
    )

resume_text = ""
if uploaded is not None:
    try:
        resume_text = read_resume(uploaded)
    except Exception:
        st.error("Could not read that file. Try another file or paste the text instead.")
if not resume_text.strip():
    resume_text = pasted
resume_text = resume_text.strip()[:MAX_CHARS]
job_text = job_text.strip()[:MAX_CHARS]

if resume_text:
    st.success(f"Resume ready: {len(resume_text):,} characters")
elif uploaded is not None:
    st.warning("No text found in that file. It may be a scanned image, so paste the text instead.")
else:
    st.info("Upload or paste your resume to get started.")


def check_ready() -> bool:
    if not api_key:
        st.error("Add your OpenRouter API key in the sidebar.")
        return False
    if not resume_text:
        st.warning("Add your resume first.")
        return False
    return True


def run_task(key: str, system_prompt: str, user_prompt: str, temperature: float = 0.4) -> None:
    with st.spinner("Working on it..."):
        try:
            st.session_state.results[key] = ask_ai(api_key, model, system_prompt, user_prompt, temperature)
        except RuntimeError as err:
            st.error(str(err))


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_score, tab_improve, tab_letter, tab_interview = st.tabs(
    ["📊 Match score", "✨ Improve resume", "✉️ Cover letter", "🎤 Interview prep"]
)

with tab_score:
    st.write("See how well your resume fits the job and what to fix first.")
    if st.button("Analyze my resume", key="btn_analyze"):
        if check_ready():
            prompt = (
                "Evaluate this resume.\n\n"
                + ANALYZE_SCHEMA
                + f"\n\nRESUME:\n{resume_text}\n\n"
                + job_block(job_text)
            )
            run_task("analysis", ANALYZE_SYSTEM, prompt, temperature=0.2)
    if "analysis" in st.session_state.results:
        show_analysis(st.session_state.results["analysis"])

with tab_improve:
    st.write("Get a sharper summary and stronger bullet points. Nothing is invented: gaps are marked with [placeholders].")
    tone = st.selectbox("Writing tone", ["Professional", "Confident", "Concise and direct", "Friendly"])
    if st.button("Rewrite my resume", key="btn_improve"):
        if check_ready():
            prompt = (
                f"Improve this resume in a {tone.lower()} tone, tailored to the job description if one is given.\n\n"
                "Write in Markdown with these sections:\n"
                "## Professional summary (3-4 lines)\n"
                "## Improved experience bullets (grouped by role; start each bullet with a strong action verb and show impact)\n"
                "## Skills to highlight\n"
                "## ATS and formatting tips (3-5 short tips)\n\n"
                f"RESUME:\n{resume_text}\n\n" + job_block(job_text)
            )
            run_task("improve", WRITER_SYSTEM, prompt)
    show_text_result("improve", "improved_resume.txt")

with tab_letter:
    st.write("Write a cover letter that uses only the facts in your resume.")
    c1, c2, c3 = st.columns(3)
    with c1:
        your_name = st.text_input("Your name", placeholder="Ayesha Khan")
    with c2:
        company = st.text_input("Company", placeholder="Acme Corp")
    with c3:
        letter_tone = st.selectbox("Tone", ["Professional", "Warm", "Confident", "Formal"])
    if st.button("Write my cover letter", key="btn_letter"):
        if check_ready():
            prompt = (
                f"Write a cover letter of 250-350 words in a {letter_tone.lower()} tone.\n"
                f"Candidate name: {your_name or '[Your name]'}\n"
                f"Company: {company or '[Company]'}\n"
                "Use only facts from the resume. Output only the letter, ready to send.\n\n"
                f"RESUME:\n{resume_text}\n\n" + job_block(job_text)
            )
            run_task("letter", WRITER_SYSTEM, prompt, temperature=0.6)
    show_text_result("letter", "cover_letter.txt")

with tab_interview:
    st.write("Practice with questions you are likely to get, plus a plan for answering each one.")
    question_count = st.slider("Number of questions", 5, 10, 7)
    if st.button("Generate interview questions", key="btn_interview"):
        if check_ready():
            prompt = (
                f"Create {question_count} likely interview questions for this candidate and role, "
                "mixing behavioral, technical and role-specific questions.\n"
                "For each question, write in Markdown:\n"
                "### Question\n"
                "**Why they ask:** one sentence\n"
                "**How to answer:** a short STAR outline (Situation, Task, Action, Result) built from the resume\n\n"
                "End with 3 smart questions the candidate can ask the interviewer.\n\n"
                f"RESUME:\n{resume_text}\n\n" + job_block(job_text)
            )
            run_task("interview", INTERVIEW_SYSTEM, prompt, temperature=0.6)
    show_text_result("interview", "interview_prep.txt")

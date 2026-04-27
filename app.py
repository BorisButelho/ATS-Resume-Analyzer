import streamlit as st
import fitz
import docx
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.graph_objects as go

st.set_page_config(page_title="ATS Resume Analyzer", layout="wide")


st.markdown("""
<style>
.main {
    background-color:#0e1117;
}
.block-container {
    padding-top:2rem;
    padding-bottom:2rem;
}
.card {
    background:#161b22;
    padding:20px;
    border-radius:14px;
    border:1px solid #30363d;
    margin-bottom:15px;
}
.big {
    font-size:28px;
    font-weight:700;
}
.small {
    color:#9da5b4;
}
.title {
    font-size:42px;
    font-weight:800;
}
.subtitle {
    color:#8b949e;
    margin-bottom:20px;
}
</style>
""", unsafe_allow_html=True)

SKILLS = [
"python","java","sql","mysql","mongodb","aws","azure","docker","kubernetes",
"flask","django","fastapi","spring","react","nodejs","git","linux",
"pandas","numpy","tableau","power bi","excel","html","css","javascript"
]


def extract_pdf(file):
    text = ""
    pdf = fitz.open(stream=file.read(), filetype="pdf")
    for page in pdf:
        text += page.get_text()
    return text

def extract_docx(file):
    doc = docx.Document(file)
    return "\n".join([p.text for p in doc.paragraphs])

def clean(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9 ]', ' ', text)
    return text

def score_calc(resume, jd):
    cv = CountVectorizer(stop_words="english")
    matrix = cv.fit_transform([resume, jd])
    score = cosine_similarity(matrix)[0][1]
    return round(score * 100, 2)

def find_skills(text):
    found = []
    for skill in SKILLS:
        if skill in text:
            found.append(skill)
    return found

def find_sections(text):
    sections = ["skills","project","experience","education","certification","internship"]
    found = []
    for sec in sections:
        if sec in text:
            found.append(sec)
    return found


st.markdown('<div class="title">ATS Resume Analyzer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-Powered Resume Screening Dashboard</div>', unsafe_allow_html=True)

left, right = st.columns(2)

with left:
    uploaded = st.file_uploader("Upload Resume", type=["pdf","docx"])

with right:
    jd = st.text_area("Paste Job Description", height=220)


if uploaded and jd:

    if uploaded.name.endswith(".pdf"):
        resume_text = extract_pdf(uploaded)
    else:
        resume_text = extract_docx(uploaded)

    resume = clean(resume_text)
    job = clean(jd)

    base_score = score_calc(resume, job)

    resume_skills = find_skills(resume)
    jd_skills = find_skills(job)

    matched = list(set(resume_skills) & set(jd_skills))
    missing = list(set(jd_skills) - set(resume_skills))

    sections = find_sections(resume)

    bonus = len(sections) * 4
    final_score = min(round(base_score + bonus), 100)

    c1,c2,c3 = st.columns(3)

    c1.markdown(f'<div class="card"><div class="small">ATS Score</div><div class="big">{final_score}%</div></div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="card"><div class="small">Matched Skills</div><div class="big">{len(matched)}</div></div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="card"><div class="small">Missing Skills</div><div class="big">{len(missing)}</div></div>', unsafe_allow_html=True)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=final_score,
        title={'text':"Resume Match"},
        gauge={
            'axis': {'range':[0,100]},
            'bar': {'thickness':0.35},
            'steps':[
                {'range':[0,50],'color':'#ff4b4b'},
                {'range':[50,75],'color':'#ffa500'},
                {'range':[75,100],'color':'#00c853'}
            ]
        }
    ))

    st.plotly_chart(fig, use_container_width=True)

    a,b = st.columns(2)

    with a:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Matched Skills")
        st.success(", ".join(matched) if matched else "No strong matches")
        st.subheader("Sections Found")
        st.info(", ".join(sections) if sections else "Few sections detected")
        st.markdown('</div>', unsafe_allow_html=True)

    with b:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Missing Skills")
        st.warning(", ".join(missing) if missing else "No major missing skills")

        st.subheader("Suggestions")

        if final_score < 50:
            st.error("Low ATS score. Add relevant technologies, projects, and measurable achievements.")
        elif final_score < 75:
            st.warning("Moderate score. Improve keyword density and project impact.")
        else:
            st.success("Strong ATS-ready profile.")
        st.markdown('</div>', unsafe_allow_html=True)

    report = f"""
ATS Resume Analyzer Report

ATS Score: {final_score}%

Matched Skills:
{", ".join(matched)}

Missing Skills:
{", ".join(missing)}

Sections Found:
{", ".join(sections)}
"""

    st.download_button(
        "Download Report",
        report,
        file_name="ATS_Report.txt",
        mime="text/plain"
    )
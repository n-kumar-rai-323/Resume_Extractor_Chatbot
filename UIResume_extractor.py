import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from pypdf import PdfReader

load_dotenv()

# ---------------- MODEL ----------------
model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# ---------------- PROMPT ----------------
prompt = ChatPromptTemplate.from_messages([
    ("system",
     """
You are an expert ATS (Applicant Tracking System) evaluator.

Analyze the resume carefully and extract structured information.

Also calculate ATS score (0 to 100) based on:
- Skills relevance
- Experience quality
- Project strength
- Education background
- Technical depth

Return accurate structured output.
"""),
    ("human", "{text}")
])

# ---------------- SCHEMA ----------------
class Resume(BaseModel):
    name: str
    email: Optional[str]
    phone: Optional[str]
    location: Optional[str]

    technical_skills: List[str]
    soft_skills: List[str]
    tools: List[str]

    experience_years: Optional[int]
    current_role: Optional[str]
    current_company: Optional[str]

    education: List[str]
    projects: List[str]

    certifications: List[str]
    achievements: List[str]

    summary: Optional[str]

    ats_score: float
    recommended_roles: List[str]

# ---------------- CHAIN (IMPORTANT FIX) ----------------
chain = prompt | model.with_structured_output(Resume)

# ---------------- PDF FUNCTION ----------------
def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# ---------------- STREAMLIT UI ----------------
st.set_page_config(page_title="📄 Resume ATS Analyzer", page_icon="📄")

st.title("📄 AI Resume ATS Analyzer")
st.write("Upload your resume PDF and get AI-powered ATS scoring + insights.")

uploaded_file = st.file_uploader("Upload Resume PDF", type=["pdf"])

if uploaded_file is not None:

    with st.spinner("Reading PDF..."):
        resume_text = extract_text_from_pdf(uploaded_file)

    if not resume_text.strip():
        st.error("❌ Could not extract text (maybe scanned PDF)")
    else:
        st.success("✅ PDF loaded successfully!")

        if st.button("🚀 Analyze Resume"):

            with st.spinner("AI is analyzing resume..."):
                result = chain.invoke({"text": resume_text})

            st.success("🎉 Analysis Completed!")

            # ---------------- PERSONAL INFO ----------------
            st.subheader("👤 Personal Info")
            st.write(f"**Name:** {result.name}")
            st.write(f"**Email:** {result.email or 'N/A'}")
            st.write(f"**Phone:** {result.phone or 'N/A'}")
            st.write(f"**Location:** {result.location or 'N/A'}")

            # ---------------- SKILLS ----------------
            st.subheader("🛠 Skills")
            st.write("**Technical Skills:**", result.technical_skills)
            st.write("**Soft Skills:**", result.soft_skills)
            st.write("**Tools:**", result.tools)

            # ---------------- EXPERIENCE ----------------
            st.subheader("💼 Experience")
            st.write(f"Years of Experience: {result.experience_years or 'N/A'}")
            st.write(f"Current Role: {result.current_role or 'N/A'}")
            st.write(f"Current Company: {result.current_company or 'N/A'}")

            # ---------------- EDUCATION ----------------
            st.subheader("🎓 Education")
            st.write(result.education)

            # ---------------- PROJECTS ----------------
            st.subheader("📁 Projects")
            st.write(result.projects)

            # ---------------- CERTIFICATIONS ----------------
            st.subheader("🏆 Certifications")
            st.write(result.certifications)

            # ---------------- ACHIEVEMENTS ----------------
            st.subheader("⭐ Achievements")
            st.write(result.achievements)

            # ---------------- SUMMARY ----------------
            st.subheader("🧠 Summary")
            st.write(result.summary or "N/A")

            # ---------------- ATS SCORE ----------------
            st.subheader("📊 ATS SCORE")

            score = result.ats_score

            if score >= 80:
                st.success(f"🔥 Excellent Resume: {score}/100")
            elif score >= 60:
                st.info(f"👍 Good Resume: {score}/100")
            elif score >= 40:
                st.warning(f"⚠️ Average Resume: {score}/100")
            else:
                st.error(f"❌ Weak Resume: {score}/100")

            # ---------------- RECOMMENDATIONS ----------------
            st.subheader("💼 Recommended Roles")
            st.write(result.recommended_roles)

            # ---------------- RAW JSON ----------------
            st.subheader("🔧 Raw JSON Output")
            st.json(result.model_dump())
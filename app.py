from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel
from typing import List, Optional
from pypdf import PdfReader
load_dotenv()

model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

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

    ats_score: Optional[float]
    recommended_roles: List[str]
    
class Project(BaseModel):
    name: str
    description: str
    technologies: List[str]

projects: List[Project]

class Education(BaseModel):
    degree: str
    university: str
    year: Optional[str]

education: List[Education]

structured_model = model.with_structured_output(Resume)

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text =""
    
    for page in reader.pages:
        text += page.extract_text() or ""
        
    return text

pdf_path = input("Enter PDF path: ")
resume_text = extract_text_from_pdf(pdf_path)
if not resume_text.strip():
    print(" Could not extract text from PDF")
else:
    result = structured_model.invoke(resume_text)
    print("\n📄 RESUME DETAILS")
    print("=" * 40)
    print(result)
    print(result.model_dump())
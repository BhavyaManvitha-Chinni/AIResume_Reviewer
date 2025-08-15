import streamlit as st
import re
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Stopword List (No nltk required) ----------
STOPWORDS = set([
    "a","an","the","and","or","is","are","was","were","in","on","at","for","to",
    "of","with","by","from","as","that","this","it","be","has","have","had"
])

# ---------- Helper Functions ----------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    words = [word for word in text.split() if word not in STOPWORDS]
    return " ".join(words)

def get_text_from_pdf(uploaded_file):
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    text = ''
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def highlight_keywords(text, keywords):
    for word in keywords:
        text = re.sub(rf'\b({word})\b', r'**\1**', text, flags=re.IGNORECASE)
    return text

def generate_resume_suggestions(missing_keywords, jd_text):
    suggestions = []
    for word in missing_keywords:
        w_lower = word.lower()
        if w_lower in jd_text.lower():
            if w_lower in ["python", "java", "sql", "power bi", "tableau", "excel"]:
                suggestions.append(f"Add '{word}' in your **Skills** section.")
            elif w_lower in ["machine learning", "data analysis", "data visualization", "statistics"]:
                suggestions.append(f"Include a project or experience demonstrating **{word}**.")
            else:
                suggestions.append(f"Consider mentioning '{word}' in your experience or projects.")
    return suggestions

def generate_sample_sentences(missing_keywords):
    sentence_templates = {
        "python": "Developed data processing scripts using Python for automation.",
        "sql": "Created and optimized SQL queries to manage large datasets.",
        "power bi": "Built interactive dashboards in Power BI to visualize key metrics.",
        "tableau": "Designed data visualizations and reports using Tableau.",
        "machine learning": "Implemented machine learning models to predict trends.",
        "excel": "Automated data analysis tasks using Excel macros and formulas."
    }
    return [sentence_templates[word.lower()] for word in missing_keywords if word.lower() in sentence_templates]

# ---------- Streamlit UI ----------
st.set_page_config(page_title="Resume & JD Analyzer", layout="wide")
st.title("🧾 Resume & Job Description Analyzer")
st.write("Upload your resume and paste a job description to see how well you match and get improvement suggestions.")

# Upload Resume
uploaded_file = st.file_uploader("📂 Upload Resume (PDF or TXT)", type=["pdf", "txt"])
resume_text = ""

if uploaded_file:
    if uploaded_file.type == "application/pdf":
        resume_text = get_text_from_pdf(uploaded_file)
    else:
        resume_text = uploaded_file.read().decode("utf-8")

# Job Description
job_description = st.text_area("📄 Paste Job Description Here")

# Analyze Button
if st.button("🔍 Analyze Fit"):
    if resume_text and job_description:
        cleaned_resume = clean_text(resume_text)
        cleaned_jd = clean_text(job_description)

        # Similarity Score
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([cleaned_resume, cleaned_jd])
        similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0] * 100

        # Display Match Score
        st.subheader("📊 Match Analysis")
        st.progress(int(similarity))
        st.success(f"✅ Match Score: {similarity:.2f}%")

        # Keyword Matching
        resume_tokens = set(cleaned_resume.split())
        jd_tokens = set(cleaned_jd.split())
        missing = jd_tokens - resume_tokens
        present = jd_tokens & resume_tokens

        st.write(f"**Matched Keywords ({len(present)}):**", ", ".join(sorted(present)))
        st.write(f"**Missing Keywords ({len(missing)}):**", ", ".join(sorted(missing)))

        # Suggestions
        st.subheader("📌 Suggestions to Improve Your Resume")
        suggestions = generate_resume_suggestions(missing, job_description)
        if suggestions:
            for s in suggestions:
                st.markdown(f"- {s}")
        else:
            st.write("✅ Your resume already covers most key terms from the job description!")

        # Sample Sentences
        st.subheader("✍️ Sentences You Can Add to Your Resume")
        sentences = generate_sample_sentences(missing)
        if sentences:
            for s in sentences:
                st.markdown(f"- {s}")
        else:
            st.write("No specific sentence suggestions. Focus on missing keywords.")

        # Highlighted Texts
        st.subheader("📌 Highlighted Resume & JD")
        st.write("**Resume with matched keywords:**")
        st.markdown(highlight_keywords(resume_text, present))

        st.write("**Job Description with matched keywords:**")
        st.markdown(highlight_keywords(job_description, present))

    else:
        st.warning("⚠ Please upload a resume and enter a job description.")

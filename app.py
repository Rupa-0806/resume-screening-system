import streamlit as st
import pandas as pd
import nltk
import re
import os
import spacy
import PyPDF2
import kagglehub

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Resume Screening System", layout="wide")

nltk.download("stopwords")

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    st.error("Run this in terminal: python -m spacy download en_core_web_sm")
    st.stop()

if "student_logged_in" not in st.session_state:
    st.session_state.student_logged_in = False
if "recruiter_logged_in" not in st.session_state:
    st.session_state.recruiter_logged_in = False
if "student_name" not in st.session_state:
    st.session_state.student_name = ""

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    stop_words = set(stopwords.words("english"))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

def extract_skills(text):
    text = str(text).lower()
    skills = [
        "python", "java", "sql", "machine learning", "deep learning",
        "nlp", "pandas", "numpy", "scikit-learn", "tensorflow",
        "react", "spring boot", "mongodb", "github", "streamlit",
        "data science", "artificial intelligence", "pytorch",
        "data analysis", "data visualization", "big data",
        "aws", "azure", "docker", "kubernetes",
        "html", "css", "javascript", "flask", "django",
        "power bi", "tableau", "excel"
    ]
    return list(set([skill for skill in skills if skill in text]))

def calculate_similarity(resume_text, job_description):
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(job_description)
    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform([resume_clean, jd_clean])
    score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    return round(score * 100, 2)

def calculate_question_score(q1, q2, q3):
    score = 0
    if q1 == "Machine Learning":
        score += 1
    if q2 == "Structured Query Language":
        score += 1
    if q3 == "Natural Language Processing":
        score += 1
    return round((score / 3) * 100, 2)

def calculate_final_score(resume_score, resume_skills, jd_skills, question_score):
    if len(jd_skills) == 0:
        skill_match_score = 0
    else:
        skill_match_score = len(set(resume_skills) & set(jd_skills)) / len(jd_skills) * 100

    final = (resume_score * 0.5) + (skill_match_score * 0.2) + (question_score * 0.3)
    return round(final, 2)

def extract_text_from_pdf(uploaded_file):
    text = ""
    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def extract_text_from_file(uploaded_file):
    if uploaded_file.type == "application/pdf":
        return extract_text_from_pdf(uploaded_file)
    elif uploaded_file.type == "text/plain":
        return uploaded_file.read().decode("utf-8")
    return ""

def save_candidate(data):
    os.makedirs("data", exist_ok=True)
    file_path = "data/candidates.csv"
    new_df = pd.DataFrame([data])

    if os.path.exists(file_path):
        old_df = pd.read_csv(file_path)
        final_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        final_df = new_df

    final_df.to_csv(file_path, index=False)

def load_candidates():
    file_path = "data/candidates.csv"
    if os.path.exists(file_path):
        return pd.read_csv(file_path)
    return pd.DataFrame()

def load_kaggle_dataset():
    path = kagglehub.dataset_download("snehaanbhawal/resume-dataset")

    try:
        df = pd.read_csv(path + "/Resume.csv")
    except:
        df = pd.read_csv(path + "/Resume/Resume.csv")

    return df, path

def logout():
    st.session_state.student_logged_in = False
    st.session_state.recruiter_logged_in = False
    st.session_state.student_name = ""

st.sidebar.title("Navigation")

if st.session_state.student_logged_in:
    page = st.sidebar.radio("Go to", ["Student Dashboard", "Logout"])
elif st.session_state.recruiter_logged_in:
    page = st.sidebar.radio("Go to", ["Recruiter Dashboard", "Logout"])
else:
    page = st.sidebar.radio("Go to", ["Home", "Student Login", "Recruiter Login"])

if page == "Home":
    st.title("📄 AI Resume Screening System")
    st.write("""
    Welcome to the AI-based Resume Screening and Candidate Ranking System.
    This system supports both student resume upload and Kaggle demo dataset screening.
    """)

    col1, col2, col3 = st.columns(3)
    col1.metric("Resume Analysis", "NLP Based")
    col2.metric("Candidate Ranking", "AI Scoring")
    col3.metric("Dataset", "Kaggle + CSV")

    st.markdown("""
    ### Features
    - Student login
    - Resume PDF/TXT upload
    - Skill extraction
    - Recruiter login
    - Kaggle dataset screening
    - Candidate ranking
    - Missing skill analysis
    """)

elif page == "Student Login":
    st.title("👩‍🎓 Student Login")

    username = st.text_input("Enter Student Name")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username.strip() != "" and password == "123":
            st.session_state.student_logged_in = True
            st.session_state.student_name = username
            st.success("Login successful!")
            st.rerun()
        else:
            st.error("Invalid login. Use password: 123")

    st.info("Demo password: 123")

elif page == "Student Dashboard":
    st.title(f"👋 Welcome, {st.session_state.student_name}")

    name = st.text_input("Full Name", value=st.session_state.student_name)
    email = st.text_input("Email")
    phone = st.text_input("Phone Number")

    role = st.selectbox(
        "Select Internship Role",
        ["Data Scientist", "Machine Learning Intern", "Python Developer", "Data Analyst", "Web Developer"]
    )

    uploaded_file = st.file_uploader("Upload Resume File", type=["pdf", "txt"])

    resume_text = ""

    if uploaded_file is not None:
        resume_text = extract_text_from_file(uploaded_file)
        st.success("Resume uploaded successfully!")

        with st.expander("Preview Extracted Resume Text"):
            st.write(resume_text[:2000])

    st.subheader("Skill Test Questions")

    q1 = st.radio(
        "1. Which field teaches computers to learn from data?",
        ["Web Design", "Machine Learning", "Networking"]
    )

    q2 = st.radio(
        "2. What is the full form of SQL?",
        ["Simple Query Logic", "Structured Query Language", "System Question Language"]
    )

    q3 = st.radio(
        "3. NLP stands for?",
        ["Natural Language Processing", "New Learning Program", "Network Layer Protocol"]
    )

    if st.button("Submit Application"):
        if name.strip() == "" or email.strip() == "" or uploaded_file is None:
            st.warning("Please fill name, email and upload resume.")
        else:
            skills_found = extract_skills(resume_text)
            question_score = calculate_question_score(q1, q2, q3)

            candidate_data = {
                "Name": name,
                "Email": email,
                "Phone": phone,
                "Role": role,
                "Resume Text": resume_text,
                "Skills Found": ", ".join(skills_found),
                "Question Score": question_score
            }

            save_candidate(candidate_data)

            st.success("Application submitted successfully!")
            st.metric("Question Score", str(question_score) + "%")
            st.write("Extracted Skills:", skills_found)

elif page == "Recruiter Login":
    st.title("🧑‍💼 Recruiter Login")

    username = st.text_input("Recruiter Username")
    password = st.text_input("Recruiter Password", type="password")

    if st.button("Login"):
        if username == "recruiter" and password == "123":
            st.session_state.recruiter_logged_in = True
            st.success("Recruiter login successful!")
            st.rerun()
        else:
            st.error("Invalid recruiter login.")

    st.info("Demo Login: username = recruiter, password = 123")

elif page == "Recruiter Dashboard":
    st.title("📊 Recruiter Dashboard")

    st.write("Recruiter can screen candidates using student uploaded resumes or Kaggle demo dataset.")

    data_source = st.radio(
        "Choose Resume Source",
        ["Student Uploaded Resumes", "Kaggle Demo Dataset"]
    )

    job_description = st.text_area(
        "Paste Job Description",
        """
We are looking for a Data Scientist with strong skills in Python, Machine Learning,
Deep Learning, SQL, NLP, Pandas, and Data Analysis.
"""
    )

    number_of_resumes = 10

    if data_source == "Kaggle Demo Dataset":
        number_of_resumes = st.slider("Select number of Kaggle resumes to analyze", 5, 100, 20)

    if st.button("Analyze and Rank Candidates"):
        if job_description.strip() == "":
            st.warning("Please enter job description.")
            st.stop()

        jd_skills = extract_skills(job_description)
        results = []

        if data_source == "Student Uploaded Resumes":
            df = load_candidates()

            if df.empty:
                st.warning("No student applications submitted yet.")
                st.stop()

            st.subheader("Submitted Student Applications")
            st.dataframe(df[["Name", "Email", "Phone", "Role", "Skills Found", "Question Score"]])

            for i in range(len(df)):
                resume_text = df["Resume Text"].iloc[i]
                resume_score = calculate_similarity(resume_text, job_description)
                resume_skills = extract_skills(resume_text)
                missing_skills = list(set(jd_skills) - set(resume_skills))
                question_score = df["Question Score"].iloc[i]

                final = calculate_final_score(resume_score, resume_skills, jd_skills, question_score)

                results.append({
                    "Candidate": df["Name"].iloc[i],
                    "Email": df["Email"].iloc[i],
                    "Role": df["Role"].iloc[i],
                    "Resume Score (%)": resume_score,
                    "Question Score (%)": question_score,
                    "Final Score (%)": final,
                    "Skills Found": ", ".join(resume_skills),
                    "Missing Skills": ", ".join(missing_skills)
                })

        else:
            with st.spinner("Downloading Kaggle dataset..."):
                df, path = load_kaggle_dataset()

            st.success("Kaggle dataset loaded successfully!")
            st.write("Dataset Path:", path)
            st.subheader("Kaggle Dataset Preview")
            st.dataframe(df.head())

            if "Resume" in df.columns:
                resume_column = "Resume"
            elif "Resume_str" in df.columns:
                resume_column = "Resume_str"
            else:
                st.error("Resume column not found in Kaggle dataset.")
                st.stop()

            if "Category" in df.columns:
                category_column = "Category"
            else:
                category_column = None

            for i in range(min(number_of_resumes, len(df))):
                resume_text = df[resume_column].iloc[i]

                resume_score = calculate_similarity(resume_text, job_description)
                resume_skills = extract_skills(resume_text)
                missing_skills = list(set(jd_skills) - set(resume_skills))

                question_score = 0
                final = calculate_final_score(resume_score, resume_skills, jd_skills, question_score)

                role = df[category_column].iloc[i] if category_column else "Kaggle Candidate"

                results.append({
                    "Candidate": f"Kaggle Candidate {i + 1}",
                    "Email": "Not Available",
                    "Role": role,
                    "Resume Score (%)": resume_score,
                    "Question Score (%)": question_score,
                    "Final Score (%)": final,
                    "Skills Found": ", ".join(resume_skills),
                    "Missing Skills": ", ".join(missing_skills)
                })

        result_df = pd.DataFrame(results)
        result_df = result_df.sort_values(by="Final Score (%)", ascending=False)

        st.success("Candidate ranking completed!")

        st.subheader("🏆 Candidate Ranking")
        st.dataframe(result_df)

        st.subheader("📊 Final Score Chart")
        st.bar_chart(result_df.set_index("Candidate")["Final Score (%)"])

        top_candidate = result_df.iloc[0]

        st.subheader("🥇 Best Candidate")
        st.write("Name:", top_candidate["Candidate"])
        st.write("Role:", top_candidate["Role"])
        st.write("Final Score:", str(top_candidate["Final Score (%)"]) + "%")
        st.write("Skills Found:", top_candidate["Skills Found"])
        st.write("Missing Skills:", top_candidate["Missing Skills"])

elif page == "Logout":
    logout()
    st.success("Logged out successfully!")
    st.rerun()
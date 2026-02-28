import pymupdf
import re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st


# data cleaning using regex

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\n',' ',text)
    text = re.sub(r'[^a-z0-9\s]','',text)
    text = re.sub(r'\s+',' ',text).strip()
    return  text



st.title("🚀 Smart Resume ATS Optimizer")
st.write("Upload your resume and paste the Job Description to see your match score!")

# 1. Text Area for Job Description
jd_input = st.text_area("Paste the Job Description Here:", height=200)

# 2. File Uploader for Resume
uploaded_file = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])

if st.button("Analyze Match Score"):
    if uploaded_file is not None and jd_input:
        with st.spinner("Analyzing documents..."):
            doc = pymupdf.open(stream = uploaded_file.read(), filetype="pdf")
            page  = doc[0]
            resume  = page.get_text()

            clean_resume = clean_text(resume)
            clean_jd = clean_text(jd_input)

            # create vectors
            cv = CountVectorizer(max_features=5000,stop_words='english')
            vectors =  cv.fit_transform([clean_resume,clean_jd]).toarray()

            # find similarity
            similarity = cosine_similarity(vectors)

            # final score
            final_score = np.round(similarity[0][1]*100)

            st.subheader(f"🎯 Your ATS Match Score: {final_score}%")

            if final_score >= 70:
                st.success("Great match! Your resume is highly tailored for this role.")
            elif final_score >= 40:
                st.warning("Good start, but you are missing some key terms.")
            else:
                st.error("Low match. You need to heavily customize your resume for this role.")

    else:
        st.error("Please provide both a Job Description and a PDF Resume.")
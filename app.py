import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import PyPDF2

st.title(" Document Plagiarism Detection System ")

# Function to read text from TXT
def read_txt(file):
    return file.read().decode("utf-8")

# Function to read text from PDF
def read_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

# File upload
file1 = st.file_uploader("Upload First Document", type=["txt", "pdf"])
file2 = st.file_uploader("Upload Second Document", type=["txt", "pdf"])

# Function for similarity
def calculate_similarity(text1, text2):
    tfidf = TfidfVectorizer().fit_transform([text1, text2])
    similarity = cosine_similarity(tfidf[0:1], tfidf[1:2])
    return similarity[0][0]

if st.button("Check Plagiarism"):
    if file1 and file2:
        # Read file1
        if file1.type == "text/plain":
            text1 = read_txt(file1)
        else:
            text1 = read_pdf(file1)

        # Read file2
        if file2.type == "text/plain":
            text2 = read_txt(file2)
        else:
            text2 = read_pdf(file2)

        # Calculate similarity
        score = calculate_similarity(text1, text2)
        percentage = round(score * 100, 2)

        st.subheader(f"Similarity Score: {percentage}%")

        if percentage > 70:
            st.error(" High Plagiarism Detected ")
        elif percentage > 40:
            st.warning(" Moderate Similarity ")
        else:
            st.success(" Low Plagiarism ")
    else:
        st.warning(" Please upload both documents ")
#pip install PyPDF2
from flask import *
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nltk import word_tokenize
from string import punctuation
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

wl = WordNetLemmatizer()

def clean_function(text):
    text = text.lower()
    text = word_tokenize(text)
    text = [t for t in text if t not in punctuation]
    text = [t for t in text if t not in stopwords.words("english")]
    text = [wl.lemmatize(t) for t in text]
    text = ",".join(text)
    return text

app = Flask(__name__)

def extract_text_pdf(pdf):
    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
        text = text + page.extract_text()
    return text

@app.route("/",methods=["GET","POST"])
def home():
    if request.method == "POST":
        resume_pdf = request.files.get("resume_pdf")
        jd_pdf = request.files.get("jd_pdf")

        resume_text = extract_text_pdf(resume_pdf)
        jd_text = extract_text_pdf(jd_pdf)

        clean_resume = clean_function(resume_text)
        clean_jd = clean_function(jd_text)

        tv = TfidfVectorizer()
        vectors = tv.fit_transform([clean_resume,clean_jd])
        score = cosine_similarity(vectors[0],vectors[1])
        score = score[0][0]
        score = round(score * 100, 2)
        msg = "Your Score is " + str(score) + "%"
        return render_template("home.html",msg=msg)
    else:
        return render_template("home.html")

if __name__ =="__main__":
    app.run(debug=True,use_reloader=True)
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize FastAPI
app = FastAPI(title="College FAQ Chatbot API", version="1.0")

# -------------------------
# Data
# -------------------------
questions = [
    "How do I register for a new semester?",
    "Semester registration kaise karu?",
    "Where can I upload required documents?",
    "Documents kahan upload karne h?",
    "How can I apply for branch change?",
    "Branch change ka process kya hai?",
    "I forgot my student login password, what should I do?",
    "Password bhul gaya, kya karu?",
    "Where can I check my class timetable?",
    "Timetable kahan milega?",
    "Where can I check my exam results?",
    "Result kahan milega?",
    "How to download hall ticket?",
    "Hall ticket kaise milega?",
    "Where can I find internship opportunities?",
    "Internship kahan milegi?",
    "How do I apply for placement?",
    "Placement me apply kaise karu?",
    "How do I pay college fees?",
    "Fees kaise pay karu?",
    "How do I join a club?",
    "Club join kaise karu?",
    "How do I join coding events?",
    "Coding competition kaise join kare?",
    "The app is not opening, what should I do?",
    "App nahi chal rahi kya karu?",
    "How do I report an issue?",
    "Problem report kaise kare?",
    "How can I book library books?",
    "Library book kaise book kare?",
    "Where can I find hostel updates?",
    "Hostel updates kahan milenge?",
    "Where are college announcements?",
    "College announcements kahan milte?",
    "Where can I apply for bonafide certificate?",
    "Bonafide certificate kaise milega?",
    "What is college timing?",
    "Hostel kab milta hai?",
    "Is attendance important?",
    "Coding club kaise join kare?",
    "What is the library timing?",
    "Sports facility available?",
    "How to get bonafide certificate?",
    "Is there any placement support?",
    "Internship kaise milegi?",
    "What is the attendance policy?",
    "When is the hackathon?",
    "Who is the placement coordinator?"
]

answers = [
    "You can register through the Student Portal > Registration section.",
    "Student Portal > Registration section se register karo.",
    "Go to Documents tab in the Student Portal.",
    "Student Portal ke Documents tab me upload karein.",
    "Contact the admin and fill Branch Change Form in Portal.",
    "Admin ko milkar Branch Change Form submit karein.",
    "Click 'Forgot Password' and reset using registered email/phone.",
    "Forgot Password pe click karke reset karein.",
    "Go to 'Schedule / Timetable' section.",
    "Schedule / Timetable section me.",
    "Results tab in the app shows your marks.",
    "Results tab me upload hota hai.",
    "Go to Exam Section > Admit Card Download.",
    "Exam Section > Admit Card se download karein.",
    "Check the Career Portal > Internships.",
    "Career Portal me Internships section dekh lo.",
    "Go to Career Portal and apply to active job drives.",
    "Career Portal me job posting pe apply karein.",
    "Payments section supports UPI, Net Banking & Cards.",
    "Payments section se UPI ya card se pay karein.",
    "Explore Clubs > Request to Join.",
    "Clubs section me jaakar Request to Join karo.",
    "Find upcoming events in Events section.",
    "Events section me register karein.",
    "Clear cache or reinstall the app then try again.",
    "Cache clear karo or reinstall karlo.",
    "Use Support section > Report a Problem.",
    "Support > Report a Problem ka option use karo.",
    "Library tab shows availability & booking options.",
    "Library tab me booking option hai.",
    "Hostel Services section has all rules and updates.",
    "Hostel Services section me sab mil jayega.",
    "Announcements appear on the Home feed.",
    "Home feed me notifications mil jayenge.",
    "Go to Student Services > Certificates Request.",
    "Student Services > Certificates request form bharo.",
    "College timing is 9:00 AM to 5:00 PM.",
    "Hostel allotment first come first serve basis hota hai.",
    "Yes, minimum 75% attendance required.",
    "Coding club join karne ke liye WhatsApp/Notice board par form milta hai.",
    "Library timing is 9 AM to 7 PM.",
    "Yes, football, cricket, badminton facilities available.",
    "Admin office me apply karna hota hai with ID card.",
    "Yes, placement cell provides training and company visits.",
    "College placement cell aur LinkedIn par internships milti hain.",
    "Minimum 75% attendance is required.",
    "Hackathon starts on November 10th.",
    "The placement coordinator is Mr. Sharma."
]

# -------------------------
# Vectorization Setup
# -------------------------
vectorizer = TfidfVectorizer()
q_vectors = vectorizer.fit_transform(questions)

# -------------------------
# Request Schema
# -------------------------
class Query(BaseModel):
    query: str

# -------------------------
# Function to get best answer
# -------------------------
def get_answer(query: str):
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, q_vectors).flatten()
    best_match = similarities.argmax()
    confidence = similarities[best_match]
    return {"answer": answers[best_match], "confidence": round(float(confidence), 3)}

# -------------------------
# API Routes
# -------------------------
@app.get("/")
def home():
    return {"message": "Welcome to the College FAQ Chatbot API!"}

@app.post("/ask")
def ask_question(request: Query):
    return get_answer(request.query)

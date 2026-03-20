import fitz
import spacy
import pickle
import numpy as np
import re

# Load NLP and Classifier
nlp = spacy.load("en_core_web_md")
try:
    with open('resume_analyzer.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("Error: resume_analyzer.pkl not found.")
    exit()

# --- VAST ROLE REQUIREMENTS DICTIONARY ---
ROLE_REQUIREMENTS = {
    "ACCOUNTANT": ["Tally", "GST", "Audit", "Taxation", "Balance Sheet", "Payroll", "QuickBooks", "Accounts Payable", "General Ledger", "Financial Reporting"],
    "ADVOCATE": ["Litigation", "Legal Research", "Drafting", "Corporate Law", "Compliance", "Contract Management", "Court Proceedings", "Arbitration", "IPR"],
    "AGRICULTURE": ["Agronomy", "Horticulture", "Irrigation", "Farming", "Soil Science", "Crop Management", "Pest Control", "Organic Farming", "Agribusiness"],
    "APPAREL": ["Fashion Design", "Merchandising", "Textile", "Garment", "Quality Control", "Sampling", "Apparel Production", "Styling", "Pattern Making"],
    "ARTS": ["Fine Arts", "Creative Direction", "Illustration", "Photography", "Visual Arts", "Exhibition", "Graphic Design", "Curation", "Performing Arts"],
    "AUTOMOBILE": ["Mechanical Engineering", "AutoCAD", "Vehicle Diagnostics", "Automotive Design", "Internal Combustion", "Chassis", "Safety Standards", "OEM"],
    "AVIATION": ["Flight Operations", "Aircraft Maintenance", "Ground Staff", "Cabin Crew", "Pilot", "Aerodynamics", "Air Traffic Control", "ICAO", "Safety Protocols"],
    "BANKING": ["Retail Banking", "Investment", "KYC", "Credit Risk", "Loans", "Wealth Management", "Core Banking", "AML", "Forex", "Customer Relationship"],
    "BPO": ["Customer Support", "Voice Process", "Inbound", "Outbound", "Telecalling", "CRM", "Quality Assurance", "SLA", "Soft Skills"],
    "BUSINESS-DEVELOPMENT": ["Lead Generation", "Sales Strategy", "Market Research", "B2B", "B2C", "Negotiation", "Revenue Growth", "Account Management", "CRM"],
    "CHEF": ["Culinary", "Menu Planning", "Food Safety", "HACCP", "Fine Dining", "Kitchen Management", "Cuisine", "Pastry", "Gourmet"],
    "CONSTRUCTION": ["Civil Engineering", "Project Estimation", "Site Supervision", "AutoCAD", "Structural Design", "BIM", "Safety Compliance", "Procurement"],
    "CONSULTANT": ["Strategy", "Advisory", "Management Consulting", "Process Improvement", "Gap Analysis", "Stakeholder Management", "Implementation", "ROI"],
    "DESIGNER": ["UI/UX", "Adobe Suite", "Photoshop", "Illustrator", "Figma", "Interaction Design", "Typography", "Prototyping", "Design Thinking"],
    "DIGITAL-MEDIA": ["Social Media Marketing", "SEO", "Content Strategy", "Copywriting", "Analytics", "PPC", "Brand Awareness", "Email Marketing"],
    "ENGINEERING": ["Java", "Python", "C++", "System Design", "Cloud Computing", "Linux", "SDLC", "Git", "DevOps", "Microservices", "SolidWorks", "MATLAB"],
    "FINANCE": ["Financial Modeling", "Corporate Finance", "Valuation", "Equity Research", "Mergers", "Acquisitions", "Treasury", "Excel Macros", "SAP FICO"],
    "FITNESS": ["Personal Training", "Nutrition", "Kinesiology", "Sports Science", "Weight Training", "Yoga", "CPR", "Dietary Planning", "Wellness"],
    "HEALTHCARE": ["Patient Care", "Nursing", "Clinical Operations", "Electronic Health Records", "Pharmacy", "Public Health", "Medical Coding", "Diagnosis"],
    "HR": ["Recruitment", "Onboarding", "Employee Relations", "HRIS", "Performance Appraisal", "Talent Acquisition", "Policy Formulation", "Retention"],
    "INFORMATION-TECHNOLOGY": ["Network Security", "Cloud Infrastructure", "Azure", "AWS", "Active Directory", "Virtualization", "ITIL", "Cybersecurity", "Firewalls"],
    "PUBLIC-RELATIONS": ["Media Relations", "Press Release", "Crisis Management", "Corporate Communication", "Publicity", "Event Management", "Spokesperson"],
    "SALES": ["Direct Sales", "Channel Sales", "Upselling", "Target Achievement", "Product Demo", "Retail", "Distribution", "Territory Management"],
    "TEACHER": ["Pedagogy", "Curriculum Development", "Classroom Management", "Education", "E-learning", "Student Assessment", "Lesson Planning", "Special Education"],
    "DATA SCIENCE": ["Python", "Machine Learning", "Deep Learning", "TensorFlow", "PyTorch", "NLP", "Computer Vision", "Statistics", "SQL", "Pandas", "Scikit-learn"]
}
def analyze_auto(pdf_path):
    # 1. Extraction
    text = ""
    with fitz.open(pdf_path) as doc:
        for page in doc: text += page.get_text()
    
    clean_text = re.sub(r'\s+', ' ', text).strip()

    # 2.Prediction with Probability
    probs = model.predict_proba([clean_text])[0]
    
    # Identify Tech-Heavy categories
    tech_categories = ['ENGINEERING', 'DATA SCIENCE', 'INFORMATION-TECHNOLOGY']
    tech_indices = [i for i, cat in enumerate(model.classes_) if cat in tech_categories]
    
    # Check if any tech keywords exist (The "Override")
    tech_triggers = ['python', 'pytorch', 'scikit-learn', 'reactjs', 'mongodb', 'neural', 'cnn']
    has_tech = any(w in clean_text.lower() for w in tech_triggers)
    
    if has_tech:
        # If tech words exist, find the highest probability tech role
        best_tech_idx = tech_indices[np.argmax(probs[tech_indices])]
        predicted_role = model.classes_[best_tech_idx]
    else:
        predicted_role = model.classes_[np.argmax(probs)]

    # 3. Dynamic Scoring based on Predicted Role
    reqs = ROLE_REQUIREMENTS.get(predicted_role, ["Experience"])
    
    # 4. Keyword Intersection
    found = [word for word in reqs if word.lower() in clean_text.lower()]
    match_score = len(found) / len(reqs) if reqs else 0

    # 5. Semantic Scoring using spaCy
    res_doc = nlp(clean_text[:1500])
    role_doc = nlp(predicted_role.lower().replace("-", " "))
    semantic_score = res_doc.similarity(role_doc)

    final_score = (match_score * 0.7) + (semantic_score * 0.3)

    return {
        "Detected Role": predicted_role,
        "Ready Score": f"{round(final_score * 100, 2)}%",
        "Matched Skills": found,
        "Missing for Role": list(set(reqs) - set(found))
    }

if __name__ == "__main__":
    # Test file path
    target_pdf = "my_resume.pdf" 
    
    try:
        res = analyze_auto(target_pdf)
        print("\n" + "█"*45)
        print(f"   AUTO-ROLE RESUME ANALYSIS   ")
        print("█"*45)
        print(f"Predicted Role : {res['Detected Role']}")
        print(f"Readiness Score: {res['Ready Score']}")
        print(f"Matched Skills : {', '.join(res['Matched Skills'])}")
        print(f"Skills to Add  : {', '.join(res['Missing for Role'])}")
        print("█"*45 + "\n")
    except Exception as e:
        print(f"Error analyzing PDF: {e}")
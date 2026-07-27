import streamlit as st


import pandas as pd
import joblib

# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="Placement Package Prediction",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ==========================================================
# Load Trained Model
# ==========================================================

model = joblib.load("placement_package_model.pkl")

# ==========================================================
# Custom CSS
# ==========================================================

st.markdown("""
<style>

/* ==========================================================
   Background Image
========================================================== */

.stApp{

background-image:
linear-gradient(rgba(255,255,255,0.08),
rgba(255,255,255,0.08)),
url("https://www.lords.ac.in/wp-content/uploads/2022/03/CareersHomePage.jpg");

background-size:cover;

background-position:center;

background-repeat:no-repeat;

background-attachment:fixed;

}

/* ==========================================================
   Main Container
========================================================== */

.main .block-container{

max-width:850px;

background:rgba(255,255,255,0.96);

padding:40px;

border-radius:22px;

box-shadow:0px 12px 35px rgba(0,0,0,.30);

margin-top:40px;

margin-bottom:40px;

}

/* ==========================================================
   Title
========================================================== */

h1{

text-align:center;

color:#00695C !important;

font-size:42px !important;

font-weight:800 !important;

margin-bottom:8px;

}



/* ==========================================================
   Subtitle
========================================================== */

.subtitle{

text-align:center;

font-size:18px;

font-weight:600;

color:#444444;

margin-bottom:30px;

}

/* ==========================================================
   Widget Labels
========================================================== */

div[data-testid="stWidgetLabel"] label,
div[data-testid="stWidgetLabel"] p{

    color:#000000 !important;
    font-size:20px !important;
    font-weight:900 !important;
    opacity:1 !important;

}

label{

    color:#000000 !important;
    font-size:80px !important;
    font-weight:10000 !important;

}

/* ==========================================================
   Number Inputs
========================================================== */

.stNumberInput input{

background:white !important;

color:black !important;

font-size:17px !important;

font-weight:600 !important;

border-radius:10px;

}

/* ==========================================================
   Selectbox
========================================================== */

.stSelectbox div[data-baseweb="select"]{

background:white !important;

color:black !important;

font-weight:600 !important;

border-radius:10px;

}

/* ==========================================================
   Slider Values
========================================================== */

.stSlider span{

color:black !important;

font-weight:bold !important;

}

/* ==========================================================
   Predict Button
========================================================== */

.stButton>button{

width:100%;

height:58px;

font-size:20px;

font-weight:bold;

border:none;

border-radius:12px;

background:linear-gradient(90deg,#00897B,#26A69A);

color:white;

transition:0.3s;

}

.stButton>button:hover{

transform:scale(1.02);

background:linear-gradient(90deg,#00695C,#00897B);

box-shadow:0px 10px 25px rgba(0,150,136,.40);

}

/* ==========================================================
   Success Box
========================================================== */

.stSuccess{

background:#E8F5E9;

border-radius:12px;

font-weight:bold;

}

/* ==========================================================
   Footer
========================================================== */

.footer{

text-align:center;

font-size:15px;

color:#444;

margin-top:40px;

}

/* ==========================================================
   Hide Streamlit Branding
========================================================== */

#MainMenu{

visibility:hidden;

}

header{

visibility:hidden;

}

footer{

visibility:hidden;

}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# Header
# ==========================================================

st.markdown("""
<h1>🎓 Placement Package Prediction</h1>

<div class="subtitle">
Predict Your Expected Campus Placement Package (LPA)
</div>
""", unsafe_allow_html=True)


# ==========================================================
# Input Fields (Vertical)
# ==========================================================

cgpa = st.slider(
    "CGPA",
    0.0,
    10.0,
    8.0
)

branch = st.selectbox(
    "Branch",
    [
        "CSE",
        "ECE",
        "EEE",
        "IT",
        "Mechanical",
        "Civil"
    ]
)

internships = st.number_input(
    "Internships",
    0,
    10,
    1
)

projects = st.number_input(
    "Projects",
    0,
    20,
    2
)

technical = st.slider(
    "Coding Skill Score",
    0,
    100,
    70
)

aptitude = st.slider(
    "Aptitude Score",
    0,
    100,
    70
)

communication = st.slider(
    "Communication Skill Score",
    0,
    100,
    70
)

certifications = st.number_input(
    "Certifications",
    0,
    20,
    2
)
# ==========================================================
# Prediction
# ==========================================================

if st.button("🚀 Predict Placement Package"):

    input_df = pd.DataFrame({
        "cgpa": [cgpa],
        "branch": [branch],
        "internships_count": [internships],
        "projects_count": [projects],
        "coding_skill_score": [technical],
        "aptitude_score": [aptitude],
        "communication_skill_score": [communication],
        "certifications_count": [certifications]
    })

    prediction = model.predict(input_df)[0]

    st.success(
        f"🎉 Estimated Placement Package: **{prediction:.2f} LPA**"
    )

    if prediction >= 12:
        st.balloons()
        st.info("Excellent profile! Keep building your technical and communication skills.")
    elif prediction >= 8:
        st.info("Very good profile. A few more projects or certifications could improve your expected package.")
    elif prediction >= 5:
        st.warning("Good foundation. Focus on internships, coding practice, and aptitude preparation.")
    else:
        st.error("Work on improving your CGPA, technical skills, projects, internships, and aptitude to increase your placement opportunities.")

# ==========================================================
# Footer
# ==========================================================


st.markdown("<br>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="footer">
        <b>Lords Institute of Engineering & Technology</b><br>
        Placement Package Prediction System<br>
        Developed using Machine Learning & Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
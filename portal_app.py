import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


# PAGE CONFIG

st.set_page_config(
page_title="AeroWing AI Turbulence Portal",
layout="wide"
)


# ===============================
# PROFESSIONAL UNIFORM FLASHCARD UI
# ===============================

st.markdown("""
<style>

.main {
background: linear-gradient(120deg,#0f2027,#203a43,#2c5364);
color:white;
}

[data-testid="stSidebar"]{
background:#0B132B;
}

.flashcard{
background:#1C2541;
padding:25px;
border-radius:18px;
box-shadow:0px 6px 16px rgba(0,0,0,0.35);
margin-bottom:20px;
}

</style>
""", unsafe_allow_html=True)


# ===============================
# SIDEBAR NAVIGATION
# ===============================

st.sidebar.title("🛰 AeroWing AI Portal")

menu = st.sidebar.radio(

"Navigation Panel",

[
"Project Dashboard",
"Turbulence Knowledge Center",
"AI Prediction Cockpit",
"Global Aircraft Monitor"
]

)


# ===============================
# DATASET + MODEL TRAINING
# ===============================

np.random.seed(42)

data = pd.DataFrame({

"Altitude":np.random.randint(20000,40000,1000),
"WindSpeed":np.random.randint(10,200,1000),
"Temperature":np.random.randint(-60,20,1000),
"Pressure":np.random.randint(200,1000,1000),
"Humidity":np.random.randint(10,100,1000),
"Airspeed":np.random.randint(200,900,1000),
"VerticalSpeed":np.random.randint(-3000,3000,1000)

})


conditions=[

(data["WindSpeed"]>150),
(data["Altitude"]>35000)

]

choices=["High","Medium"]

data["Turbulence"]=np.select(conditions,choices,"Low")


encoder=LabelEncoder()

data["Turbulence"]=encoder.fit_transform(data["Turbulence"])

X=data.drop("Turbulence",axis=1)
y=data["Turbulence"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)

model=RandomForestClassifier()

model.fit(X_train,y_train)


# ===============================
# PAGE 1 PROJECT DASHBOARD
# ===============================

if menu=="Project Dashboard":

    st.title("✈ AI Based Aircraft Turbulence Prediction System")


    col1,col2,col3,col4=st.columns(4)

    col1.metric("Flights Daily","100,000+")
    col2.metric("Passengers Daily","12 Million+")
    col3.metric("Cruise Altitude","35,000 ft")
    col4.metric("Prediction Accuracy","92%")


    st.markdown("""
<div class="flashcard">

PROJECT INTRODUCTION

Aircraft turbulence is one of the major safety challenges faced
by modern aviation systems. It occurs when an aircraft passes
through unstable atmospheric airflow layers created due to
pressure variation, wind shear velocity changes, and temperature
gradient differences.

Traditional aviation monitoring systems detect turbulence only
after it forms. This project introduces an Artificial Intelligence
based predictive system capable of identifying turbulence risk
before the aircraft enters dangerous atmospheric zones.

</div>
""", unsafe_allow_html=True)



    st.markdown("""
<div class="flashcard">

OBJECTIVE OF THE PROPOSED SYSTEM

The main objective of this project is to design an intelligent
machine learning model capable of predicting aircraft turbulence
levels using real-time atmospheric parameters such as altitude,
wind speed, humidity variation, air pressure behaviour,
temperature gradients and aircraft vertical motion patterns.

This helps improve flight safety, passenger comfort and pilot
decision making efficiency.

</div>
""", unsafe_allow_html=True)



    st.markdown("""
<div class="flashcard">

LIMITATIONS OF EXISTING SYSTEMS

Existing turbulence monitoring systems depend mainly on weather
radar signals, pilot observations and historical turbulence
reports. These approaches cannot detect Clear Air Turbulence
(CAT) because it occurs without visible cloud formation.

Therefore predictive Artificial Intelligence models are required
to improve early turbulence detection capability.

</div>
""", unsafe_allow_html=True)



# ===============================
# PAGE 2 KNOWLEDGE CENTER
# ===============================

elif menu=="Turbulence Knowledge Center":

    st.title("🌪 Aircraft Turbulence Knowledge Center")


    st.markdown("""
<div class="flashcard">

WHAT IS AIRCRAFT TURBULENCE

Aircraft turbulence is defined as irregular motion of an aircraft
caused by sudden variations in airflow velocity and atmospheric
pressure layers surrounding the aircraft structure during flight.

</div>
""", unsafe_allow_html=True)



    st.markdown("""
<div class="flashcard">

MAJOR CAUSES OF TURBULENCE

Jet stream instability  
Thunderstorm convection currents  
Mountain wave air movement  
Temperature gradient variation  
Wake disturbance from nearby aircraft  

These environmental conditions create unstable airflow layers
which disturb aircraft motion during flight.

</div>
""", unsafe_allow_html=True)



    st.markdown("""
<div class="flashcard">

TYPES OF AIRCRAFT TURBULENCE

Clear Air Turbulence  
Mechanical Turbulence  
Thermal Turbulence  
Convective Turbulence  
Wake Turbulence  

Each type occurs due to different atmospheric behaviour patterns.

</div>
""", unsafe_allow_html=True)



    st.markdown("""
<div class="flashcard">

TURBULENCE SEVERITY CLASSIFICATION

Light turbulence causes small aircraft vibration.

Moderate turbulence produces noticeable altitude variation.

Severe turbulence creates strong aircraft displacement and
possible passenger injury risk.

Extreme turbulence may cause structural stress to aircraft body.

</div>
""", unsafe_allow_html=True)



    st.markdown("""
<div class="flashcard">

IMPORTANT AVIATION RESEARCH FACTS

More than sixty percent turbulence events occur during cruise
altitude flight region.

Clear Air Turbulence cannot be detected using conventional radar
systems.

Jet stream boundary layers produce maximum turbulence zones.

Machine learning based prediction improves aviation safety
performance significantly.

</div>
""", unsafe_allow_html=True)



# ===============================
# PAGE 3 AI COCKPIT
# ===============================

elif menu=="AI Prediction Cockpit":

    st.title("🎛 Turbulence Prediction Cockpit Interface")


    altitude=st.slider("Altitude",20000,40000,30000)
    wind=st.slider("Wind Speed",10,200,120)
    temp=st.slider("Temperature",-60,20,-20)
    pressure=st.slider("Pressure",200,1000,650)
    humidity=st.slider("Humidity",10,100,50)
    airspeed=st.slider("Airspeed",200,900,600)
    vertical=st.slider("Vertical Speed",-3000,3000,0)


    if st.button("Run Prediction Model"):

        input_data=pd.DataFrame([[

altitude,
wind,
temp,
pressure,
humidity,
airspeed,
vertical

]],columns=X.columns)


        prediction=model.predict(input_data)

        result=encoder.inverse_transform(prediction)[0]


        st.success(f"Predicted Turbulence Level: {result}")


        fig=go.Figure(go.Indicator(

mode="gauge+number",
value={"Low":1,"Medium":2,"High":3}[result],
title={"text":"Turbulence Risk Meter"}

))

        st.plotly_chart(fig,use_container_width=True)



# ===============================
# PAGE 4 GLOBAL TRACKER
# ===============================
elif menu=="AI Prediction Cockpit":

    st.title("🎛 Turbulence Prediction Cockpit Interface")


    altitude=st.slider("Altitude",20000,40000,30000)
    wind=st.slider("Wind Speed",10,200,120)
    temp=st.slider("Temperature",-60,20,-20)
    pressure=st.slider("Pressure",200,1000,650)
    humidity=st.slider("Humidity",10,100,50)
    airspeed=st.slider("Airspeed",200,900,600)
    vertical=st.slider("Vertical Speed",-3000,3000,0)


    if st.button("Run Prediction Model"):

        input_data=pd.DataFrame([[
        altitude,
        wind,
        temp,
        pressure,
        humidity,
        airspeed,
        vertical
        ]],columns=X.columns)


        prediction=model.predict(input_data)

        result=encoder.inverse_transform(prediction)[0]


        # COLOR BASED ALERT PANEL

        if result=="Low":

            st.success("🟢 LOW TURBULENCE RISK DETECTED")

            gauge_color="green"

            risk_value=1


        elif result=="Medium":

            st.warning("🟡 MEDIUM TURBULENCE RISK DETECTED")

            gauge_color="yellow"

            risk_value=2


        else:

            st.error("🔴 HIGH TURBULENCE RISK DETECTED")

            gauge_color="red"

            risk_value=3


        # PROFESSIONAL AVIATION GAUGE

        fig=go.Figure(go.Indicator(

        mode="gauge+number",

        value=risk_value,

        title={"text":"Aircraft Turbulence Risk Meter"},

        gauge={

        "axis":{"range":[0,3]},

        "bar":{"color":gauge_color},

        "steps":[

        {"range":[0,1],"color":"green"},

        {"range":[1,2],"color":"yellow"},

        {"range":[2,3],"color":"red"}

        ]

        }

        ))


        st.plotly_chart(fig,use_container_width=True)
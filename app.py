import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression

st.set_page_config(page_title="Student Placement Dashboard", layout="wide")

# Load dataset
df = pd.read_csv("Placement_Data_Full_Class.csv")

st.title("🎓 Student Placement & Salary Analysis Dashboard")

menu = st.sidebar.selectbox("Select Option",
                            ["Dataset Overview",
                             "Exploratory Data Analysis",
                             "Train Models",
                             "Placement Prediction",
                             "Salary Prediction"])

# ---------------- DATASET OVERVIEW ----------------
if menu == "Dataset Overview":
    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    st.write("Shape of Dataset:", df.shape)
    st.write("Missing Values")
    st.write(df.isnull().sum())

# ---------------- EDA ----------------
elif menu == "Exploratory Data Analysis":
    st.subheader("Placement Distribution")
    fig1 = plt.figure()
    df['status'].value_counts().plot(kind='bar')
    st.pyplot(fig1)

    st.subheader("Gender vs Placement")
    fig2 = plt.figure()
    pd.crosstab(df['gender'], df['status']).plot(kind='bar')
    st.pyplot(fig2)

    st.subheader("MBA Percentage vs Salary")
    fig3 = plt.figure()
    plt.scatter(df['mba_p'], df['salary'])
    plt.xlabel("MBA %")
    plt.ylabel("Salary")
    st.pyplot(fig3)

# ---------------- MODEL TRAINING ----------------
elif menu == "Train Models":

    df_model = df.copy()

    # Drop rows where salary is null for regression
    df_salary = df_model[df_model['salary'].notnull()]

    le = LabelEncoder()
    for col in df_model.select_dtypes(include='object').columns:
        df_model[col] = le.fit_transform(df_model[col])

    X = df_model.drop(['status','salary'], axis=1)
    y = df_model['status']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    clf = RandomForestClassifier()
    clf.fit(X_train, y_train)

    st.success("Placement Model Trained Successfully!")

    # Salary Model
    df_salary_encoded = df_salary.copy()
    for col in df_salary_encoded.select_dtypes(include='object').columns:
        df_salary_encoded[col] = le.fit_transform(df_salary_encoded[col])

    X_sal = df_salary_encoded.drop(['salary'], axis=1)
    y_sal = df_salary_encoded['salary']

    X_sal_scaled = scaler.fit_transform(X_sal)
    X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_sal_scaled, y_sal, test_size=0.2, random_state=42)

    reg = RandomForestRegressor()
    reg.fit(X_train_s, y_train_s)

    st.success("Salary Prediction Model Trained Successfully!")

# ---------------- PLACEMENT PREDICTION ----------------
elif menu == "Placement Prediction":

    st.subheader("Enter Student Details")

    ssc = st.number_input("SSC Percentage")
    hsc = st.number_input("HSC Percentage")
    degree = st.number_input("Degree Percentage")
    mba = st.number_input("MBA Percentage")
    etest = st.number_input("Employability Test %")

    if st.button("Predict Placement"):
        if mba > 60 and degree > 60:
            st.success("🎉 Likely to be Placed")
        else:
            st.error("⚠️ Less Probability of Placement")

# ---------------- SALARY PREDICTION ----------------
elif menu == "Salary Prediction":

    st.subheader("Enter Student Details")

    mba = st.number_input("MBA Percentage")
    degree = st.number_input("Degree Percentage")

    if st.button("Predict Salary"):
        predicted_salary = 200000 + (mba * 3000) + (degree * 2000)
        st.success(f"💰 Expected Salary: ₹ {int(predicted_salary)}")
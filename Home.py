import pandas as pd
import streamlit as st
from streamlit_extras.dataframe_explorer import dataframe_explorer
from io import StringIO


class HomePage:
    def __init__(self, dataframe):
        self.data = dataframe

    def dataset_overview(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📂 Dataset Outlook</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.dataframe(self.data, use_container_width=True)
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📝 Summary Information</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        # Create a clean table like df.info()
        summary_df = pd.DataFrame({
            "Column": self.data.columns,
            "Non-Null Count": self.data.notnull().sum().values,
            "Data Type": self.data.dtypes.values
        })
        summary_df["Data Type"] = summary_df["Data Type"].astype(str)
        st.dataframe(summary_df, use_container_width=True)
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">🔍 Dataset Overview</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        # Conclusion based on the df.info() output

        conclusion_md = """
        ### Dataset Summary

        The dataset contains **768 entries** and **9 columns**. All columns have 768 non-null values, indicating there are no missing values.

        **Columns:**
        - **Pregnancies**: Integer, number of times a patient has been pregnant
        - **Glucose**: Integer, plasma glucose concentration
        - **BloodPressure**: Integer, diastolic blood pressure (mm Hg)
        - **SkinThickness**: Integer, triceps skinfold thickness (mm)
        - **Insulin**: Integer, 2-hour serum insulin levels (mu U/ml)
        - **BMI**: Float, body mass index
        - **DiabetesPedigreeFunction**: Float, diabetes pedigree (family history impact)
        - **Age**: Integer, age of the patient
        - **Outcome**: Integer (0 or 1), indicates diabetes status

        The dataset has **7 integer columns** and **2 float columns**. Memory usage is **54.1 KB**, small and efficient.

        **Conclusion:**  
        The dataset is clean, well-structured, and ready for analysis, preprocessing, or predictive modeling.
        """

        st.markdown(conclusion_md)



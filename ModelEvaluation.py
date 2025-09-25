from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
from io import StringIO
import streamlit as st
import seaborn as sns
import pandas as pd


class ModelEval:
    def __init__(self, model, X_test, y_test):
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.y_pred = model.predict(X_test)

    def classification_repo(self):
        buffer = StringIO()
        report = classification_report(self.y_test, self.y_pred)
        st.code(report)

    def confusion_matrix(self):
        cm = confusion_matrix(self.y_test, self.y_pred)
        tn, fn, fp, tp = cm.ravel()
        with plt.style.context(plt.style.available[16]):
            fig, axes = plt.subplots(figsize=(12, 6))
            sns.heatmap(cm, annot=True, cmap="coolwarm", ax=axes)
            axes.set_ylabel("actual predicted count")
            axes.set_xlabel("false predicted count")
            st.pyplot(fig)
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">💡 Model Intuition & Insights</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Put explanation in a DataFrame
        data = {
            "Category": ["True Positive (TP)", "True Negative (TN)",
                         "False Positive (FP)", "False Negative (FN)"],
            "Count": [tp, tn, fp, fn],
            "Meaning": [
                "Diabetic patients correctly predicted as Diabetic",
                "Non-Diabetic patients correctly predicted as Non-Diabetic",
                "Non-Diabetic patients wrongly predicted as Diabetic (Type I error)",
                "Diabetic patients wrongly predicted as Non-Diabetic (Type II error)"
            ]
        }

        df = pd.DataFrame(data)

        # Show as a nice table
        st.table(df)

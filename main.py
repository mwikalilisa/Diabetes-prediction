import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
from Home import HomePage as Home
import joblib
from ModelEvaluation import *
from XAI import ExplainableAI, ExplainableAI2

@st.cache_resource
def load_model(model_name):
    models = joblib.load("models.jb")
    model = None
    if model_name == "Decision Tree Classifier":
        model = models["dt"]
    if model_name == "Random Forest Classifier":
        model = models["rf"]
    if model_name == "XGB RF Classifier":
        model = models["xgb"]
    if model:
        return model
    else:
        st.warning("Model Undefined")


@st.cache_resource
def load_splits():
    X_train, y_train, X_test, y_test = joblib.load("splits.jb").values()
    return X_train, y_train, X_test, y_test


def main():
    # setting the sidebar
    with st.sidebar:
        raw_data = st.file_uploader("Upload csv file")
        st.image("file.png", width=150)
        # Options menu
        options = option_menu(
            menu_title=None,
            options=["Homepage", "Modelling", "Explainable AI"],
            icons=["house", "bar-chart", "cpu"],
            orientation="horizontal"
        )
        st.sidebar.success("Select an option above.")
        with open("modelling.html", "rb") as file:
            file_data = file.read()
        # Sidebar download button
        st.sidebar.download_button(
            label="📥 Download preprocessing.html",
            data=file_data,
            file_name="preprocessing.html",
            mime="text/html"
        )
    # Pages --> Instantiations
    if raw_data:
        df = pd.read_csv(raw_data)
        X_train, y_train, X_test, y_test = load_splits()
        if options == "Homepage":
            home = Home(df)
            home.dataset_overview()
        if options == "Explainable AI":
            model = None
            st.markdown("---")
            models = st.selectbox(
                "Choose Model",
                [] + ["Decision Tree Classifier", "XGB RF Classifier", "Random Forest Classifier"]
            )
            if models == "Decision Tree Classifier":
                # Fetching the model
                model = load_model(models)
            if models == "Random Forest Classifier":
                model = load_model(models)
            if models == "XGB RF Classifier":
                model = load_model(models)

            if model and models != "XGB RF Classifier":
                explainable_ai = ExplainableAI(model, X_test, y_test)
                explainable_ai.traditional_modelling()
                explainable_ai.absolute_mean_shap_plot()
                explainable_ai.beeswarm_plot()
                explainable_ai.dependence_plot()
                explainable_ai.waterfall_plot()
                explainable_ai.forced_plot()
                st.success(f"Plotting range = {0} - {len(X_test - 1)}")
                explainable_ai.stacked_forced_plot()
            elif model and models == "XGB RF Classifier":
                explainable_ai2 = ExplainableAI2(model, X_test, y_test)
                explainable_ai2.absolute_mean_shap_plot()
                explainable_ai2.beeswarm_plot()
                explainable_ai2.dependence_plot()
                explainable_ai2.waterfall_plot()
                explainable_ai2.forced_plot()
                st.success(f"Plotting range = {0} - {len(X_test - 1)}")
                explainable_ai2.stacked_forced_plot()
        if options == "Modelling":
            model = None
            st.markdown("---")
            models = st.selectbox(
                "Choose Model",
                [] + ["Decision Tree Classifier", "XGB RF Classifier", "Random Forest Classifier"]
            )
            if models == "Decision Tree Classifier":
                # Fetching the model
                model = load_model(models)
            if models == "Random Forest Classifier":
                model = load_model(models)
            if models == "XGB RF Classifier":
                model = load_model(models)
            if model is not None:
                # Printing the classification report
                evaluation = ModelEval(model, X_test, y_test)
                st.markdown(
                    """
                    <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                        <h3 style="color:#1B4F72; text-align:center;">📊 Classification Report</h3>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                evaluation.classification_repo()
                # Getting the confusion matrix
                st.markdown(
                    """
                    <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                        <h3 style="color:#1B4F72; text-align:center;">🩺 Confusion Matrix Results</h3>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                evaluation.confusion_matrix()

    else:
        st.warning("No file uploaded")


# Running the main function
if __name__ == "__main__":
    main()

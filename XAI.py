import shap
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components


def st_shap(plot, height=None):
    """Display a SHAP JS plot in Streamlit."""
    shap_html = f"<head>{shap.getjs()}</head><body>{plot.html()}</body>"
    components.html(shap_html, height=height)


class ExplainableAI:
    def __init__(self, model, X_test, y_test):
        self.X_test = X_test
        self.y_test = y_test
        self.model = model
        # Initializing javascript
        shap.initjs()
        # Creating the explainer object
        self.explainer = shap.Explainer(model)
        # Getting the shape values
        self.shap_values = self.explainer(X_test)

    def traditional_modelling(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊Feature Importances</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        importances = self.model.feature_importances_
        feature_names = [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age"
        ]
        with plt.style.context(plt.style.available[16]):
            fig, axes = plt.subplots()
            plt.bar(x=feature_names, height=importances)
            plt.xlabel("Features")
            plt.ylabel("Feature importances")
            plt.xticks(rotation=80)
        st.pyplot(fig)
        st.markdown("""
               ### 🔎 Understanding Feature Importances
               This bar chart shows how much each feature contributes to the model's predictions.

               - Higher bars = greater importance in classifying whether a patient is diabetic.
               - For example, if **Glucose** is the tallest bar, the model relies heavily on glucose levels to decide.
               - Note: This is a *global measure*, meaning it looks at the model as a whole, not individual patients.
               """)

    def beeswarm_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊Beeswarm Shap Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        fig, axes = plt.subplots()
        shap_plot = shap.plots.beeswarm(self.shap_values[:, :, 0], show=False)
        st.pyplot(fig)
        st.markdown(r"""
        ### 🐝 SHAP Beeswarm Plot  

        The beeswarm plot combines feature importance with the distribution of SHAP values across all patients:  

        - Each **dot** represents one patient (sample).  
        - The **position on the x-axis** shows the SHAP value → how much that feature pushed the prediction towards diabetic (positive) or non-diabetic (negative).  
        - The **color** of each dot shows the actual value of the feature for that patient (e.g., low to high glucose).  
        - Features are ordered by their overall importance (mean absolute SHAP value).  

        **Interpretation:**  
        - Wide spread = the feature has a strong but variable effect across patients.  
        - If dots are mostly to the right → higher feature values increase diabetes risk.  
        - If dots are mostly to the left → higher feature values decrease diabetes risk.  
        - Example: If **Glucose** shows red dots on the right and blue dots on the left, it means high glucose strongly increases diabetes risk, while low glucose decreases it.  

        This plot gives a **global overview** of which features matter most, while also showing **individual variation** across patients.
        """)

    def dependence_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊 Dependence SHAP Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        # List of available columns
        feature_names = [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age"
        ]

        # Main feature selection
        main_feature = st.selectbox(
            "Choose one feature for the SHAP plot (main):",
            options=feature_names
        )
        main_feature_index = feature_names.index(main_feature)

        # Target feature selection (optional)
        target_feature = st.selectbox(
            "Choose one feature for the SHAP plot (target):",
            options=feature_names + ["None"]
        )
        target_feature_index = (
            feature_names.index(target_feature) if target_feature != "None" else None
        )
        # SHAP dependence scatter plot
        shap_plot = shap.plots.scatter(
            self.shap_values[:, main_feature_index, 1],
            color=self.shap_values[:, target_feature_index, 1] if target_feature_index is not None else None
        )
        st.pyplot(shap_plot)
        st.markdown(r"""
        ### 🔗 SHAP Dependence Plot  

        This plot shows how the SHAP value of a feature changes as the feature’s value changes,  
        while also highlighting potential **interactions** with another feature.  

        - **X-axis** → Actual value of the selected feature.  
        - **Y-axis** → SHAP value (impact on model prediction).  
        - **Color** → Another feature’s value, to show interaction effects.  

        **Interpretation:**  
        - A clear upward or downward trend means the feature has a consistent effect on predictions.  
        - If color bands separate clearly → the main feature’s effect depends on the second (interaction) feature.  
        - Example: If **Glucose** SHAP values rise with glucose levels, and color shows **BMI**,  
          then patients with high BMI might experience an even stronger glucose effect on diabetes risk.  

        This is both a **local + global explanation**:  
        - **Global**: shows the overall relationship between a feature and its SHAP value.  
        - **Local**: each dot still represents one patient.  
        """)

    def absolute_mean_shap_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊Absolute Mean Shap Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        fig, axes = plt.subplots()
        shap_plot = shap.plots.bar(self.shap_values[:, :, 1], show=False)
        st.pyplot(fig)
        st.markdown(r"""
        ### 📊 Absolute Mean SHAP Values  

        This plot shows the **average impact** of each feature on the model’s predictions,  
        regardless of whether the impact increases or decreases the outcome.  

        The calculation is based on the mean of the absolute SHAP values:  

        $$
        \text{Mean}(|SHAP_j|) = \frac{1}{N} \sum_{i=1}^{N} \big| \phi_{i,j} \big|
        $$   

        **Interpretation:**  
        - **Higher values** → the feature has a stronger influence on predictions.  
        - Example: if **BMI** has a large mean SHAP value, it means BMI consistently impacts the diabetes predictions.  
        - This is a **global explanation**, summarizing feature impact across all patients.  
        """)

    def forced_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊 SHAP Forced Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        sample_index_forced = st.number_input(
            label="Select sample index for SHAP forced plot",
            min_value=0,
            max_value=len(self.X_test) - 1,
            value=0,
            step=1
        )
        predicted_class = self.model.predict(self.X_test)[sample_index_forced]
        st.success(f"Predicted class = {'diabetic' if predicted_class == 1 else 'non-diabetic'}")
        # JS-based force plot
        shap_force_plot = shap.plots.force(
            self.shap_values[sample_index_forced, :, predicted_class],
            matplotlib=False
        )
        st_shap(shap_force_plot, height=300)
        st.markdown(r"""
        ### 🎯 SHAP Force Plot  

        The force plot explains a **single prediction**, showing how features push the model’s output  
        from the **base value** (average prediction) to the final result for one patient.  

        - **Base value (ϕ₀)** → the average model prediction across all patients.  
        - **Red arrows** → features that increase the prediction (push towards diabetes).  
        - **Blue arrows** → features that decrease the prediction (push towards non-diabetic).  
        - The **final position** of the arrows = the patient’s actual predicted value.  

        **Interpretation:**  
        - The stronger (longer) the arrow, the more influential the feature.  
        - Example: If **Insulin** shows a long blue arrow, low insulin strongly pushed the prediction towards non-diabetic for this patient.  
        - This is a **local explanation**, unique to the selected patient.  

        Formula reminder:  
        $$
        \hat{y}_i = \phi_0 + \sum_{j=1}^{M} \phi_{i,j}
        $$  
        """)

    def waterfall_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊 SHAP Waterfall Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        sample_index_waterfall = st.number_input(
            label="Select sample index for SHAP waterfall plot",
            min_value=0,
            max_value=len(self.X_test) - 1,
            value=0,
            step=1
        )
        predicted_class = self.model.predict(self.X_test)[sample_index_waterfall]
        st.success(f"Predicted class = {'diabetic' if predicted_class == 1 else 'non-diabetic'}")
        fig, axes = plt.subplots()
        shap.plots.waterfall(self.shap_values[sample_index_waterfall, :, predicted_class])
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown(r"""
        ### 🌊 SHAP Waterfall Plot  

        The waterfall plot explains **one prediction in detail**, showing how the model started from the **base value** (average model output)  
        and moved step by step to the final prediction for that patient.  

        - **Base value** → the average prediction across all patients (reference point).  
        - **Red bars** → features that pushed the prediction **higher** (towards diabetes).  
        - **Blue bars** → features that pushed the prediction **lower** (towards non-diabetic).  
        - The **final value** → the model’s output for the selected patient.  

        **Interpretation:**  
        - The longer the bar, the stronger that feature influenced this prediction.  
        - Example: If **Glucose** has a large red bar, it means high glucose strongly pushed this patient’s prediction towards diabetic.  
        - This explanation is **local** (patient-specific), unlike the beeswarm or mean SHAP plots which are global.  

        Formula reminder:  
        $$
        \hat{y}_i = \phi_0 + \sum_{j=1}^{M} \phi_{i,j}
        $$  
        """)

    def stacked_forced_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊 SHAP Stacked Force Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        # Limit for number of samples to display
        min_val = st.number_input(
            label="Minimum value",
            min_value=0,
            max_value=len(self.X_test) - 1,
            value=0,
            step=1
        )
        max_val = st.number_input(
            label="Maximum value",
            min_value=0,
            max_value=len(self.X_test) - 1,
            value=10,
            step=1
        )
        # Getting the predicted classes
        pred_class = st.number_input(
            label="Choose a class to analyze",
            min_value=0,
            max_value=1,
            value=0,
            step=1
        )
        # Slice your shap_values for multiple samples
        shap_slice = self.shap_values[min_val:max_val, :, pred_class]
        try:
            shap_force = shap.plots.force(shap_slice)
            st_shap(shap_force, height=300 * (max_val - min_val))
            st.markdown(r"""
            ### 🏗️ SHAP Stacked Force Plot  

            The stacked force plot displays **multiple patients’ explanations at once**,  
            so you can compare how different features contribute to predictions across a group.  

            - Each **row** corresponds to one patient.  
            - The **base value** is shown in the middle (average model prediction).  
            - **Red segments** → features pushing the prediction higher (towards diabetes).  
            - **Blue segments** → features pushing the prediction lower (towards non-diabetic).  
            - The **length of each segment** shows how much that feature contributed.  

            **Interpretation:**  
            - Patterns across patients reveal which features consistently drive predictions.  
            - Example: If **Glucose** is always a strong red contribution across rows, it’s a universal driver of diabetic predictions.  
            - Variation across rows shows **personalized factors** — different patients may be influenced by different features.  

            Mathematical view (per patient \(i\)):  
            $$
            \hat{y}_i = \phi_0 + \sum_{j=1}^{M} \phi_{i,j}
            $$  

            By stacking patients, this plot shows how the same formula applies across many individuals,  
            highlighting both **common drivers** and **patient-specific differences**.  
            """)

        except Exception as e:
            st.error(f"Error displaying stacked force plot: {e}")


class ExplainableAI2:
    def __init__(self, model, X_test, y_test):
        self.X_test = X_test
        self.y_test = y_test
        self.model = model
        # Initializing javascript
        shap.initjs()
        # Creating the explainer object
        self.explainer = shap.Explainer(model)
        # Getting the shape values
        self.shap_values = self.explainer(X_test)

    def beeswarm_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊Beeswarm Shap Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        fig, axes = plt.subplots()
        shap_plot = shap.plots.beeswarm(self.shap_values, show=False)
        st.pyplot(fig)
        st.markdown(r"""
                ### 🐝 SHAP Beeswarm Plot  

                The beeswarm plot combines feature importance with the distribution of SHAP values across all patients:  

                - Each **dot** represents one patient (sample).  
                - The **position on the x-axis** shows the SHAP value → how much that feature pushed the prediction towards diabetic (positive) or non-diabetic (negative).  
                - The **color** of each dot shows the actual value of the feature for that patient (e.g., low to high glucose).  
                - Features are ordered by their overall importance (mean absolute SHAP value).  

                **Interpretation:**  
                - Wide spread = the feature has a strong but variable effect across patients.  
                - If dots are mostly to the right → higher feature values increase diabetes risk.  
                - If dots are mostly to the left → higher feature values decrease diabetes risk.  
                - Example: If **Glucose** shows red dots on the right and blue dots on the left, it means high glucose strongly increases diabetes risk, while low glucose decreases it.  

                This plot gives a **global overview** of which features matter most, while also showing **individual variation** across patients.
                """)

    def absolute_mean_shap_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊Absolute Mean Shap Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        fig, axes = plt.subplots()
        shap_plot = shap.plots.bar(self.shap_values, show=False)
        st.pyplot(fig)
        st.markdown(r"""
              ### 📊 Absolute Mean SHAP Values  

              This plot shows the **average impact** of each feature on the model’s predictions,  
              regardless of whether the impact increases or decreases the outcome.  

              The calculation is based on the mean of the absolute SHAP values:  

              $$
              \text{Mean}(|SHAP_j|) = \frac{1}{N} \sum_{i=1}^{N} \big| \phi_{i,j} \big|
              $$   

              **Interpretation:**  
              - **Higher values** → the feature has a stronger influence on predictions.  
              - Example: if **BMI** has a large mean SHAP value, it means BMI consistently impacts the diabetes predictions.  
              - This is a **global explanation**, summarizing feature impact across all patients.  
              """)

    def waterfall_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊 SHAP Waterfall Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        sample_index_waterfall = st.number_input(
            label="Select sample index for SHAP waterfall plot",
            min_value=0,
            max_value=len(self.X_test) - 1,
            value=0,
            step=1
        )
        predicted_class = self.model.predict(self.X_test)[sample_index_waterfall]
        st.success(f"Predicted class = {'diabetic' if predicted_class == 1 else 'non-diabetic'}")
        fig, axes = plt.subplots()
        shap.plots.waterfall(self.shap_values[sample_index_waterfall], show=False)
        plt.tight_layout()
        st.pyplot(fig)
        st.markdown(r"""
             ### 🌊 SHAP Waterfall Plot  

             The waterfall plot explains **one prediction in detail**, showing how the model started from the **base value** (average model output)  
             and moved step by step to the final prediction for that patient.  

             - **Base value** → the average prediction across all patients (reference point).  
             - **Red bars** → features that pushed the prediction **higher** (towards diabetes).  
             - **Blue bars** → features that pushed the prediction **lower** (towards non-diabetic).  
             - The **final value** → the model’s output for the selected patient.  

             **Interpretation:**  
             - The longer the bar, the stronger that feature influenced this prediction.  
             - Example: If **Glucose** has a large red bar, it means high glucose strongly pushed this patient’s prediction towards diabetic.  
             - This explanation is **local** (patient-specific), unlike the beeswarm or mean SHAP plots which are global.  

             Formula reminder:  
             $$
             \hat{y}_i = \phi_0 + \sum_{j=1}^{M} \phi_{i,j}
             $$  
             """)

    def forced_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊 SHAP Forced Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        sample_index_forced = st.number_input(
            label="Select sample index for SHAP forced plot",
            min_value=0,
            max_value=len(self.X_test) - 1,
            value=0,
            step=1
        )
        predicted_class = self.model.predict(self.X_test)[sample_index_forced]
        st.success(f"Predicted class = {'diabetic' if predicted_class == 1 else 'non-diabetic'}")
        # JS-based force plot
        shap_force_plot = shap.plots.force(
            self.shap_values[sample_index_forced],
            matplotlib=False
        )
        st_shap(shap_force_plot, height=300)

        st.markdown(r"""
        ### 🎯 SHAP Force Plot  

        The force plot explains a **single prediction**, showing how features push the model’s output  
        from the **base value** (average prediction) to the final result for one patient.  

        - **Base value (ϕ₀)** → the average model prediction across all patients.  
        - **Red arrows** → features that increase the prediction (push towards diabetes).  
        - **Blue arrows** → features that decrease the prediction (push towards non-diabetic).  
        - The **final position** of the arrows = the patient’s actual predicted value.  

        **Interpretation:**  
        - The stronger (longer) the arrow, the more influential the feature.  
        - Example: If **Insulin** shows a long blue arrow, low insulin strongly pushed the prediction towards non-diabetic for this patient.  
        - This is a **local explanation**, unique to the selected patient.  

        Formula reminder:  
        $$
        \hat{y}_i = \phi_0 + \sum_{j=1}^{M} \phi_{i,j}
        $$  
        """)

    def stacked_forced_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊 SHAP Stacked Force Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )
        # Limit for number of samples to display
        min_val = st.number_input(
            label="Minimum value",
            min_value=0,
            max_value=len(self.X_test) - 1,
            value=0,
            step=1
        )
        max_val = st.number_input(
            label="Maximum value",
            min_value=0,
            max_value=len(self.X_test) - 1,
            value=10,
            step=1
        )
        # Slice your shap_values for multiple samples
        shap_slice = self.shap_values[min_val:max_val]
        try:
            shap_force = shap.plots.force(shap_slice)
            st_shap(shap_force, height=300 * (max_val - min_val))
            st.markdown(r"""
                        ### 🏗️ SHAP Stacked Force Plot  

                        The stacked force plot displays **multiple patients’ explanations at once**,  
                        so you can compare how different features contribute to predictions across a group.  

                        - Each **row** corresponds to one patient.  
                        - The **base value** is shown in the middle (average model prediction).  
                        - **Red segments** → features pushing the prediction higher (towards diabetes).  
                        - **Blue segments** → features pushing the prediction lower (towards non-diabetic).  
                        - The **length of each segment** shows how much that feature contributed.  

                        **Interpretation:**  
                        - Patterns across patients reveal which features consistently drive predictions.  
                        - Example: If **Glucose** is always a strong red contribution across rows, it’s a universal driver of diabetic predictions.  
                        - Variation across rows shows **personalized factors** — different patients may be influenced by different features.  

                        Mathematical view (per patient \(i\)):  
                        $$
                        \hat{y}_i = \phi_0 + \sum_{j=1}^{M} \phi_{i,j}
                        $$  

                        By stacking patients, this plot shows how the same formula applies across many individuals,  
                        highlighting both **common drivers** and **patient-specific differences**.  
                        """)

        except Exception as e:
            st.error(f"Error displaying stacked force plot: {e}")

    def dependence_plot(self):
        st.markdown(
            """
            <div style="background-color:#D6EAF8; padding:10px; margin-top:20px; margin-bottom:20px; border-radius:8px">
                <h3 style="color:#1B4F72; text-align:center;">📊 Dependence SHAP Plot</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        # List of available columns
        feature_names = [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age"
        ]

        # Main feature selection
        main_feature = st.selectbox(
            "Choose one feature for the SHAP plot (main):",
            options=feature_names
        )
        main_feature_index = feature_names.index(main_feature)

        # Target feature selection (optional)
        target_feature = st.selectbox(
            "Choose one feature for the SHAP plot (target):",
            options=feature_names + ["None"]
        )
        target_feature_index = (
            feature_names.index(target_feature) if target_feature != "None" else None
        )
        # SHAP dependence scatter plot
        shap_plot = shap.plots.scatter(
            self.shap_values[:, main_feature],
            color=self.shap_values[:, target_feature] if target_feature_index is not None else None
        )
        st.pyplot(shap_plot)
        st.markdown(r"""
             ### 🔗 SHAP Dependence Plot  

             This plot shows how the SHAP value of a feature changes as the feature’s value changes,  
             while also highlighting potential **interactions** with another feature.  

             - **X-axis** → Actual value of the selected feature.  
             - **Y-axis** → SHAP value (impact on model prediction).  
             - **Color** → Another feature’s value, to show interaction effects.  

             **Interpretation:**  
             - A clear upward or downward trend means the feature has a consistent effect on predictions.  
             - If color bands separate clearly → the main feature’s effect depends on the second (interaction) feature.  
             - Example: If **Glucose** SHAP values rise with glucose levels, and color shows **BMI**,  
               then patients with high BMI might experience an even stronger glucose effect on diabetes risk.  

             This is both a **local + global explanation**:  
             - **Global**: shows the overall relationship between a feature and its SHAP value.  
             - **Local**: each dot still represents one patient.  
             """)

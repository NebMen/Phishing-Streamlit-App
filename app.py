# Streamlit app to load and use trained Decision Tree, Neural Network, and Logistic Regression models
import os
import pickle
import pandas as pd
from PIL import Image
import streamlit as st

from url_parser import parse_url_to_dataframe, parse_url_details, MODEL_COLUMNS

# Helper function to find files across organized folders or root directory
def resolve_path(*relative_paths):
    for rel_path in relative_paths:
        full_path = os.path.join(os.getcwd(), rel_path)
        if os.path.exists(full_path):
            return full_path
    return os.path.join(os.getcwd(), relative_paths[0])

# Set page config for better appearance
st.set_page_config(page_title='Detecting Phishing', page_icon=':shield:', layout='centered')

# Add custom header with styling
st.markdown(
    """
    <div style='background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%); padding: 2rem 1rem; border-radius: 10px; margin-bottom: 2rem;'>
        <h1 style='color: #fff; text-align: center; font-size: 2.5rem; margin: 0;'>🛡️ Detecting Phishing</h1>
        <p style='color: #e0e0e0; text-align: center; font-size: 1.15rem; margin-top: 0.5rem;'>
            Analyze links in real-time or upload a dataset to detect phishing attempts with AI!
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# Optional illustration icon (SVG)
st.markdown(
    """
    <div style='text-align:center; margin-bottom: 1.5rem;'>
        <svg width="80" height="80" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
        <circle cx="12" cy="12" r="10" fill="#2a5298"/>
        <path d="M12 6v6l4 2" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    </div>
    """,
    unsafe_allow_html=True
)

# Load feature names (from example file if available, or default MODEL_COLUMNS)
sample_csv_path = resolve_path('data/phishingtest2.csv', 'phishingtest2.csv')
if os.path.exists(sample_csv_path):
    df_example = pd.read_csv(sample_csv_path)
    X_cols = [c for c in df_example.columns if c != 'label']
else:
    X_cols = MODEL_COLUMNS

# Load trained models from models/ directory (with root fallback)
dt_path = resolve_path('models/decision_tree_model.pkl', 'decision_tree_model.pkl')
nn_path = resolve_path('models/neural_network_model.pkl', 'neural_network_model.pkl')
lr_path = resolve_path('models/log_reg_model.pkl', 'log_reg_model.pkl')

with open(dt_path, 'rb') as f:
    model_dt = pickle.load(f)
with open(nn_path, 'rb') as f:
    model_nn = pickle.load(f)
with open(lr_path, 'rb') as f:
    model_lr = pickle.load(f)

# Sidebar info
st.sidebar.title('About')
st.sidebar.info('This app utilizes Decision Tree, Neural Network, and Logistic Regression models to predict phishing websites.')

# Sidebar image
image_path = resolve_path('assets/man_fishing.jpg', 'man_fishing.jpg')
if os.path.exists(image_path):
    try:
        img = Image.open(image_path)
        st.sidebar.image(img)
    except Exception as img_err:
        st.sidebar.caption(f'Image could not be rendered: {img_err}')
else:
    st.sidebar.caption('Mascot image not found in assets directory.')

# Navigation tabs: Single URL Analysis vs. Batch CSV Dataset Upload
tab_url, tab_csv = st.tabs(['🔗 Analyze Single URL', '📁 Upload CSV Dataset'])

# -------------------------------------------------------------
# TAB 1: Real-time URL Feature Parser & Prediction
# -------------------------------------------------------------
with tab_url:
    st.subheader('Enter a URL to Detect Phishing')
    st.write('Simply paste any link below. Features like slashes, dots, hyphens, and lengths will be extracted automatically.')
    
    url_input = st.text_input(
        'Website URL',
        placeholder='e.g., https://paypal.com/signin/verify.php?token=xyz or http://example.com/login',
        help='Paste the full URL or domain. The parser will automatically extract the 30 features for the AI models.'
    )
    
    fetch_live = st.checkbox(
        'Perform live DNS & Response-Time lookup',
        value=False,
        help='Checks live server response time and resolved IPs. Leave unchecked for instant sub-millisecond lexical analysis.'
    )
    
    if st.button('Inspect URL & Predict', type='primary', use_container_width=True):
        if not url_input.strip():
            st.warning('⚠️ Please enter a URL first.')
        else:
            with st.spinner('Parsing URL features and inspecting link...'):
                input_df, components = parse_url_details(url_input, fetch_live=fetch_live)
                
                # Model predictions
                pred_dt = model_dt.predict(input_df)[0]
                pred_nn = model_nn.predict(input_df)[0]
                pred_lr = model_lr.predict(input_df)[0]
            
            st.write('### Prediction Results:')
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown('**Decision Tree**')
                if pred_dt == 1:
                    st.error('🚨 Likely Phishing')
                else:
                    st.success('✅ Likely Legitimate')
                    
            with col2:
                st.markdown('**Neural Network**')
                if pred_nn == 1:
                    st.error('🚨 Likely Phishing')
                else:
                    st.success('✅ Likely Legitimate')
                    
            with col3:
                st.markdown('**Logistic Regression**')
                if pred_lr == 1:
                    st.error('🚨 Likely Phishing')
                else:
                    st.success('✅ Likely Legitimate')
            
            # Show component breakdown
            with st.expander('🧩 View Parsed URL Components'):
                comp_df = pd.DataFrame(list(components.items()), columns=['Component', 'Extracted Value'])
                st.table(comp_df)
                
            # Show the full 30 extracted numeric features
            with st.expander('🔍 View All 30 Extracted Feature Values'):
                st.dataframe(input_df)

# -------------------------------------------------------------
# TAB 2: Batch CSV Dataset Upload
# -------------------------------------------------------------
with tab_csv:
    st.subheader('Batch Dataset Upload')
    st.write('Upload a CSV dataset containing URL features to test in bulk.')
    uploaded_file = st.file_uploader('Choose a CSV file', type='csv', key='csv_uploader')

    if uploaded_file is not None:
        input_df = pd.read_csv(uploaded_file)
        # Ensure only the columns used for training are present
        cols_to_use = [c for c in X_cols if c in input_df.columns]
        input_df = input_df[cols_to_use]
        st.write('### Input Data:')
        st.dataframe(input_df)

        # Model selection buttons
        col1, col2, col3, col4 = st.columns(4)
        predict_dt = col1.button('Predict with Decision Tree', key='btn_dt')
        predict_mlp = col2.button('Predict with MLP', key='btn_mlp')
        predict_lr = col3.button('Predict with Logistic Regression', key='btn_lr')
        
        # --- Persist classification report view using st.session_state ---
        if 'show_report' not in st.session_state:
            st.session_state['show_report'] = False
        if col4.button('Generate Classification Report', key='btn_report'):
            st.session_state['show_report'] = True

        if st.session_state['show_report']:
            st.subheader("Model Evaluation (on entire dataset):")
            model_choice = st.radio('Select model for evaluation:', ['Decision Tree', 'Neural Network', 'Logistic Regression'])

            from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
            eval_csv_path = resolve_path('data/Phishing_clean.csv', 'Phishing_clean.csv')
            
            if os.path.exists(eval_csv_path):
                df_eval = pd.read_csv(eval_csv_path)
                y_eval = df_eval['label']
                X_eval = df_eval.drop(columns=['label'])

                if model_choice == 'Decision Tree':
                    y_pred = model_dt.predict(X_eval)
                elif model_choice == 'Neural Network':
                    y_pred = model_nn.predict(X_eval)
                elif model_choice == 'Logistic Regression':
                    y_pred = model_lr.predict(X_eval)
                else:
                    y_pred = None

                if y_pred is not None:
                    st.write(f"Accuracy: {accuracy_score(y_eval, y_pred):.4f}")
                    st.write(f"Precision: {precision_score(y_eval, y_pred):.4f}")
                    st.write(f"Recall: {recall_score(y_eval, y_pred):.4f}")
                    st.write(f"F1 Score: {f1_score(y_eval, y_pred):.4f}")
                    st.subheader("Classification Report:")
                    report = classification_report(y_eval, y_pred, output_dict=True)
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df)
                    st.subheader("Confusion Matrix:")
                    cm = confusion_matrix(y_eval, y_pred)
                    st.write(cm)
            else:
                st.warning(f'Evaluation dataset not found at {eval_csv_path}.')

            if st.button('Back to Main Menu', key='btn_back'):
                st.session_state['show_report'] = False

        # Make predictions for uploaded CSV
        def display_predictions(model_name, predictions):
            st.success(f'{model_name} Prediction complete!')
            st.write('### Predictions:')
            if len(predictions) == 1:
                val = predictions[0]
                if val == 1:
                    st.write("<span style='color:red; font-size:1.1rem; font-weight:bold;'>Likely from a Phishing Website (🚨 1)</span>", unsafe_allow_html=True)
                else:
                    st.write("<span style='color:green; font-size:1.1rem; font-weight:bold;'>Likely from a Legitimate Website (✅ 0)</span>", unsafe_allow_html=True)
            else:
                result_df = input_df.copy()
                result_df['Prediction'] = ['Phishing (1)' if p == 1 else 'Legitimate (0)' for p in predictions]
                st.dataframe(result_df)
                phish_count = sum(predictions == 1)
                legit_count = sum(predictions == 0)
                st.info(f"Summary: **{phish_count}** phishing sites detected, **{legit_count}** legitimate sites.")

        if predict_dt:
            predictions = model_dt.predict(input_df)
            display_predictions('Decision Tree', predictions)
            
        if predict_mlp:
            predictions = model_nn.predict(input_df)
            display_predictions('Neural Network', predictions)
                    
        if predict_lr:
            predictions = model_lr.predict(input_df)
            display_predictions('Logistic Regression', predictions)

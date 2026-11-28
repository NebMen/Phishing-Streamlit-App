# Streamlit app to load and use trained Decision Tree, Neural Network, and Logistic Regression models
import os
import pickle
import pandas as pd
from PIL import Image
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

from url_parser import parse_url_to_dataframe, parse_url_details, MODEL_COLUMNS

# Helper function to find files across organized folders or root directory
def resolve_path(*relative_paths):
    for rel_path in relative_paths:
        full_path = os.path.join(os.getcwd(), rel_path)
        if os.path.exists(full_path):
            return full_path
    return os.path.join(os.getcwd(), relative_paths[0])

# Set page config for better appearance
st.set_page_config(page_title='Phishing Website Detection', page_icon=':shield:', layout='wide')

# Add custom header with styling
st.markdown(
    """
    <div style='background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%); padding: 1.8rem 1.5rem; border-radius: 10px; margin-bottom: 1.5rem;'>
        <h1 style='color: #fff; text-align: center; font-size: 2.3rem; margin: 0;'>🛡️ Phishing Website Detection</h1>
        <p style='color: #e0e0e0; text-align: center; font-size: 1.1rem; margin-top: 0.4rem;'>
            AI-driven threat detection: Inspect individual links in real time or evaluate batch datasets.
        </p>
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
st.sidebar.info(
    'This app uses **Machine Learning** to classify websites as **Phishing** or **Legitimate**.\n\n'
    '- **Decision Tree**: Top accuracy (~99.6%)\n'
    '- **Neural Network (MLP)**: Non-linear classifier\n'
    '- **Logistic Regression**: Linear baseline'
)

# Sidebar image
image_path = resolve_path('assets/man_fishing.jpg', 'man_fishing.jpg')
if os.path.exists(image_path):
    try:
        img = Image.open(image_path)
        st.sidebar.image(img)
    except Exception as img_err:
        st.sidebar.caption(f'Image could not be rendered: {img_err}')

# Navigation tabs: Single URL Analysis vs. Batch CSV Dataset Upload
tab_url, tab_csv = st.tabs(['🔗 Analyze Single URL', '📁 Batch CSV Dataset']) # tab_benchmark, '📊 Global Model Benchmark' | may add in the future

# -------------------------------------------------------------
# TAB 1: Real-time URL Feature Parser & Prediction
# -------------------------------------------------------------
with tab_url:
    st.subheader('Inspect an Individual URL')
    st.write('Paste any website link to parse its syntactic features, query DNS, and evaluate phishing probability across all 3 models.')
    
    col_input, col_opt = st.columns([3, 1])
    with col_input:
        url_input = st.text_input(
            'Website URL',
            placeholder='e.g., https://paypal-security-update.com/login.php?token=xyz or https://google.com',
            help='Paste full URL or domain. Protocol (http/https) is handled automatically.'
        )
    with col_opt:
        st.write('**Options**')
        fetch_live = st.checkbox(
            'Live DNS & Ping',
            value=True,
            help='Resolves live IP addresses and measures HTTP round-trip latency. Turn off for instant offline parsing.'
        )
    
    if st.button('🔍 Inspect URL & Predict', type='primary', use_container_width=True):
        if not url_input.strip():
            st.warning('⚠️ Please enter a URL first.')
        else:
            with st.spinner('Parsing URL structure & running models...'):
                input_df, components, diagnostics = parse_url_details(url_input, fetch_live=fetch_live)
                
                # Model predictions and probabilities
                pred_dt = model_dt.predict(input_df)[0]
                pred_nn = model_nn.predict(input_df)[0]
                pred_lr = model_lr.predict(input_df)[0]
                
                # Class 1 probability (Phishing confidence %)
                proba_dt = model_dt.predict_proba(input_df)[0][1] * 100
                proba_nn = model_nn.predict_proba(input_df)[0][1] * 100
                proba_lr = model_lr.predict_proba(input_df)[0][1] * 100
                
                votes = [pred_dt, pred_nn, pred_lr]
                phish_votes = sum(votes)

            # Consensus Banner
            st.write('---')
            st.write('### 🎯 Overall Assessment')
            if phish_votes == 3:
                st.error('🚨 **HIGH RISK: Unanimous Phishing Threat Detected (3 / 3 models agree)**\n\nAll AI models flagged this URL as malicious. Avoid interacting with or submitting credentials to this link.')
            elif phish_votes == 2:
                st.warning('⚠️ **SUSPICIOUS LINK: Majority Flagged as Phishing (2 / 3 models agree)**\n\nTwo models detected structural patterns consistent with phishing attacks. Proceed with extreme caution.')
            elif phish_votes == 1:
                st.info('🟡 **BORDERLINE LINK: Mixed Signals (1 / 3 models flagged)**\n\nOne model flagged unusual features, while two models considered it benign. Review the feature breakdown below.')
            else:
                st.success('✅ **LOW RISK: Likely Legitimate Website (0 / 3 models flagged)**\n\nAll models classified this link as safe and consistent with legitimate web properties.')

            # Detailed Model Cards with Confidence Meters
            st.write('### 🤖 Individual Model Confidence')
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('#### Decision Tree')
                if pred_dt == 1:
                    st.markdown("<span style='color:#ff4b4b; font-size:1.2rem; font-weight:bold;'>🚨 Phishing</span>", unsafe_allow_html=True)
                else:
                    st.markdown("<span style='color:#00c853; font-size:1.2rem; font-weight:bold;'>✅ Legitimate</span>", unsafe_allow_html=True)
                st.progress(proba_dt / 100.0)
                st.caption(f'Phishing Risk: **{proba_dt:.1f}%** | Legitimate: **{100 - proba_dt:.1f}%**')

            with c2:
                st.markdown('#### Neural Network (MLP)')
                if pred_nn == 1:
                    st.markdown("<span style='color:#ff4b4b; font-size:1.2rem; font-weight:bold;'>🚨 Phishing</span>", unsafe_allow_html=True)
                else:
                    st.markdown("<span style='color:#00c853; font-size:1.2rem; font-weight:bold;'>✅ Legitimate</span>", unsafe_allow_html=True)
                st.progress(proba_nn / 100.0)
                st.caption(f'Phishing Risk: **{proba_nn:.1f}%** | Legitimate: **{100 - proba_nn:.1f}%**')

            with c3:
                st.markdown('#### Logistic Regression')
                if pred_lr == 1:
                    st.markdown("<span style='color:#ff4b4b; font-size:1.2rem; font-weight:bold;'>🚨 Phishing</span>", unsafe_allow_html=True)
                else:
                    st.markdown("<span style='color:#00c853; font-size:1.2rem; font-weight:bold;'>✅ Legitimate</span>", unsafe_allow_html=True)
                st.progress(proba_lr / 100.0)
                st.caption(f'Phishing Risk: **{proba_lr:.1f}%** | Legitimate: **{100 - proba_lr:.1f}%**')

            # Explainable AI: Suspicious Red Flags
            st.write('### 🚩 Suspicious Heuristic Flags')
            red_flags = []
            if input_df['directory_length'].iloc[0] > 30:
                red_flags.append(f"**Abnormally Deep Directory Path**: {input_df['directory_length'].iloc[0]} characters in directory path.")
            if input_df['length_url'].iloc[0] > 75:
                red_flags.append(f"**Excessive URL Length**: {input_df['length_url'].iloc[0]} characters total.")
            if input_df['qty_dot_domain'].iloc[0] > 1:
                red_flags.append(f"**Multiple Domain Dots**: {input_df['qty_dot_domain'].iloc[0]} dots in hostname (potential sub-domain obfuscation).")
            if input_df['qty_hyphen_directory'].iloc[0] > 0:
                red_flags.append(f"**Hyphen in Directory**: {input_df['qty_hyphen_directory'].iloc[0]} hyphen(s) inside path.")
            if input_df['qty_params'].iloc[0] > 2:
                red_flags.append(f"**High Parameter Count**: {input_df['qty_params'].iloc[0]} query parameters passed.")

            if red_flags:
                for rf in red_flags:
                    st.markdown(f'- ⚠️ {rf}')
            else:
                st.markdown('- 🟢 No common obfuscation or abnormal path patterns detected.')

            # DNS & Diagnostic Cards
            st.write('### 🌐 Network & DNS Diagnostics')
            d1, d2, d3 = st.columns(3)
            with d1:
                st.metric('Resolved IP Count', input_df['qty_ip_resolved'].iloc[0])
            with d2:
                st.metric('Response Latency', components['Response Latency'])
            with d3:
                st.metric('Primary Resolved IP', diagnostics['resolved_ips'][0] if diagnostics['resolved_ips'] else 'None / Offline')

            # Expandable Raw Details
            with st.expander('🧩 View Parsed URL Components'):
                comp_df = pd.DataFrame(list(components.items()), columns=['Component', 'Extracted Value'])
                st.table(comp_df)
                
            with st.expander('🔍 View All 30 Calculated Numeric Feature Values'):
                st.dataframe(input_df)

# -------------------------------------------------------------
# TAB 2: Batch CSV Dataset Upload & Evaluation
# -------------------------------------------------------------
with tab_csv:
    st.subheader('Batch Dataset Upload')
    st.write('Upload a CSV dataset containing pre-extracted URL features to test in bulk.')
    uploaded_file = st.file_uploader('Choose a CSV file', type='csv', key='csv_uploader')

    if uploaded_file is not None:
        input_raw = pd.read_csv(uploaded_file)
        has_labels = 'label' in input_raw.columns

        cols_to_use = [c for c in X_cols if c in input_raw.columns]
        input_features = input_raw[cols_to_use]
        st.write('### Uploaded Dataset Preview:')
        st.dataframe(input_features.head(10))

        # Scenario A: Ground Truth Label is Available -> Classification Report & Evaluation
        if has_labels:
            st.success('✅ Ground truth column (`label`) detected! You can generate full classification metrics.')
            y_true = input_raw['label']
            
            model_eval_choice = st.selectbox(
                'Select Model to Evaluate:',
                ['Decision Tree', 'Neural Network (MLP)', 'Logistic Regression'],
                key='eval_model_select'
            )
            
            selected_model = model_dt if model_eval_choice == 'Decision Tree' else (model_nn if model_eval_choice == 'Neural Network (MLP)' else model_lr)
            y_pred = selected_model.predict(input_features)

            acc = accuracy_score(y_true, y_pred)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            # Key Metrics Cards
            st.write('#### Key Performance Indicators:')
            m1, m2, m3, m4 = st.columns(4)
            m1.metric('Accuracy', f'{acc * 100:.2f}%')
            m2.metric('Precision (Phishing)', f'{prec * 100:.2f}%')
            m3.metric('Recall (Catch Rate)', f'{rec * 100:.2f}%', help='Most critical in security: percentage of actual phishing attacks successfully detected.')
            m4.metric('F1-Score', f'{f1 * 100:.2f}%')

            # Classification Report Table
            st.write('#### Detailed Classification Report:')
            rep_dict = classification_report(y_true, y_pred, target_names=['Legitimate (0)', 'Phishing (1)'], output_dict=True, zero_division=0)
            st.dataframe(pd.DataFrame(rep_dict).transpose().style.format({'precision': '{:.4f}', 'recall': '{:.4f}', 'f1-score': '{:.4f}', 'support': '{:.0f}'}))

            # Confusion Matrix
            st.write('#### Confusion Matrix:')
            cm = confusion_matrix(y_true, y_pred)
            cm_df = pd.DataFrame(
                cm,
                index=['Actual Legitimate (0)', 'Actual Phishing (1)'],
                columns=['Predicted Legitimate (0)', 'Predicted Phishing (1)']
            )
            st.table(cm_df)
            
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                st.caption(f'🛡️ **True Positives (Phishing Caught)**: {tp} | ⚠️ **False Negatives (Phishing Missed)**: {fn} | ❌ **False Positives (False Alarms)**: {fp} | ✅ **True Negatives (Legitimate Allowed)**: {tn}')

            # Model Comparison Section
            if st.button('⚖️ Compare All 3 Models Side-by-Side'):
                comp_data = []
                for name, m in [('Decision Tree', model_dt), ('Neural Network', model_nn), ('Logistic Regression', model_lr)]:
                    preds = m.predict(input_features)
                    comp_data.append({
                        'Model': name,
                        'Accuracy': f'{accuracy_score(y_true, preds)*100:.2f}%',
                        'Precision': f'{precision_score(y_true, preds, zero_division=0)*100:.2f}%',
                        'Recall (Phishing)': f'{recall_score(y_true, preds, zero_division=0)*100:.2f}%',
                        'F1-Score': f'{f1_score(y_true, preds, zero_division=0)*100:.2f}%'
                    })
                st.table(pd.DataFrame(comp_data))

        # Scenario B: Unlabeled Dataset -> Bulk Triage & Predictions
        else:
            st.info('ℹ️ No `label` column found. Running batch triage predictions...')
            
            b_col1, b_col2, b_col3 = st.columns(3)
            do_dt = b_col1.button('Predict with Decision Tree', use_container_width=True)
            do_nn = b_col2.button('Predict with Neural Network', use_container_width=True)
            do_lr = b_col3.button('Predict with Logistic Regression', use_container_width=True)

            if do_dt or do_nn or do_lr:
                active_model = model_dt if do_dt else (model_nn if do_nn else model_lr)
                active_name = 'Decision Tree' if do_dt else ('Neural Network' if do_nn else 'Logistic Regression')
                
                preds = active_model.predict(input_features)
                probs = active_model.predict_proba(input_features)[:, 1] * 100
                
                result_df = input_raw.copy()
                result_df['Prediction'] = ['Phishing (1)' if p == 1 else 'Legitimate (0)' for p in preds]
                result_df['Phishing_Risk_%'] = probs.round(1)

                phish_count = sum(preds == 1)
                legit_count = sum(preds == 0)
                total_count = len(preds)

                st.write(f'### Batch Triage Results ({active_name}):')
                t1, t2, t3 = st.columns(3)
                t1.metric('Total Scanned', total_count)
                t2.metric('Phishing Flagged', f'{phish_count} ({(phish_count/total_count)*100:.1f}%)')
                t3.metric('Legitimate Cleared', f'{legit_count} ({(legit_count/total_count)*100:.1f}%)')

                st.dataframe(result_df)
                
                csv_bytes = result_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    '📥 Download Predictions CSV',
                    data=csv_bytes,
                    file_name='phishing_predictions_output.csv',
                    mime='text/csv'
                )

# # -------------------------------------------------------------
# # TAB 3: Global Model Benchmark on Full Training Corpus
# # -------------------------------------------------------------
# with tab_benchmark:
#     st.subheader('Model Benchmark on Complete Dataset (Phishing_clean.csv)')
#     st.write('Review overall model validation benchmarks across the full ~130,000 instance corpus.')

#     eval_csv_path = resolve_path('data/Phishing_clean.csv', 'Phishing_clean.csv')

#     @st.cache_data
#     def load_benchmark_data(path):
#         df_bench = pd.read_csv(path)
#         y = df_bench['label']
#         X = df_bench.drop(columns=['label'])
#         return X, y

#     if os.path.exists(eval_csv_path):
#         if st.button('🚀 Run Benchmark Evaluation'):
#             with st.spinner('Calculating benchmark metrics across corpus...'):
#                 X_bench, y_bench = load_benchmark_data(eval_csv_path)
                
#                 benchmarks = []
#                 for name, m in [('Decision Tree', model_dt), ('Neural Network (MLP)', model_nn), ('Logistic Regression', model_lr)]:
#                     preds = m.predict(X_bench)
#                     benchmarks.append({
#                         'Model': name,
#                         'Accuracy': f'{accuracy_score(y_bench, preds)*100:.2f}%',
#                         'Precision': f'{precision_score(y_bench, preds, zero_division=0)*100:.2f}%',
#                         'Recall': f'{recall_score(y_bench, preds, zero_division=0)*100:.2f}%',
#                         'F1-Score': f'{f1_score(y_bench, preds, zero_division=0)*100:.2f}%'
#                     })
                
#                 st.write('### Benchmark Comparison:')
#                 st.table(pd.DataFrame(benchmarks))
                
#                 st.write('#### Decision Tree Classification Report:')
#                 dt_preds = model_dt.predict(X_bench)
#                 st.dataframe(pd.DataFrame(classification_report(y_bench, dt_preds, output_dict=True)).transpose())
#     else:
#         st.warning(f'Benchmark dataset not found at {eval_csv_path}.')

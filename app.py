import streamlit as st
import cv2
import numpy as np
import pandas as pd
from io import BytesIO

# Import your existing modules
try:
    from align import align_sheet
    from scanner import scanner
    GREEN = (0, 255, 0)
    BLUE = (255, 0, 0)
    RED = (0, 0, 255)
except ImportError as e:
    st.error(f"Error importing local modules: {e}. Make sure scanner.py, align.py, and omr_utils.py are in the same folder.")
    st.stop()

# --- Helper Functions ---

def load_image(uploaded_file):
    """Converts a Streamlit uploaded file to an OpenCV image."""
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    return img

def annotate_image(img, grid, key, radius):
    """Visualizes the detected answers on the image."""
    annotated_img = img.copy()
    for idx, value in key.items():
        if value < 1:
            color = RED if value == -1 else BLUE
            for j in range(grid.shape[1]):
                x, y = grid[idx - 1, j].astype(int)
                cv2.circle(annotated_img, (x, y), radius=radius, color=color, thickness=2)
        else:
            x, y = grid[idx - 1, value - 1].astype(int)
            cv2.circle(annotated_img, (x, y), radius=radius, color=GREEN, thickness=2)
    return annotated_img

def convert_df_to_excel(df):
    """Generates an Excel file in memory."""
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='OMR Results')
    processed_data = output.getvalue()
    return processed_data

# --- Main App Logic ---

def main():
    st.set_page_config(page_title="OMR Scanner App", layout="wide")
    
    if 'sessions' not in st.session_state:
        st.session_state['sessions'] = {}

    st.sidebar.title("OMR Dashboard")
    page = st.sidebar.radio("Navigate", ["Dashboard", "Add Session", "Results"])

    # --- Page 1: Dashboard ---
    if page == "Dashboard":
        st.title("📊 Dashboard Overview")
        total_sessions = len(st.session_state['sessions'])
        total_sheets = sum(len(s['results']) for s in st.session_state['sessions'].values())
        
        col1, col2 = st.columns(2)
        col1.metric("Total Sessions", total_sessions)
        col2.metric("Total Sheets Scanned", total_sheets)
        st.info("Go to 'Add Session' to upload new OMR sheets.")

    # --- Page 2: Add Session ---
    elif page == "Add Session":
        st.title("➕ Create New Session")
        with st.form("session_form"):
            session_name = st.text_input("Session Name", placeholder="e.g., Final Exam Class 10")
            uploaded_files = st.file_uploader("Upload OMR Sheets", type=['png', 'jpg', 'jpeg'], accept_multiple_files=True)
            submitted = st.form_submit_button("Process Sheets")

        if submitted:
            if not session_name or not uploaded_files:
                st.error("Please provide a name and upload files.")
            elif session_name in st.session_state['sessions']:
                st.error("Session name already exists.")
            else:
                results_data = []
                progress_bar = st.progress(0)
                status_text = st.empty()

                for i, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Processing {uploaded_file.name}...")
                    img = load_image(uploaded_file)
                    
                    try:
                        aligned_img = align_sheet(img)
                        grid, total_ques, key, radius = scanner(aligned_img)
                        
                        if grid is None:
                            st.warning(f"Skipping {uploaded_file.name}: Could not detect bubbles.")
                            continue
                            
                        final_img = annotate_image(aligned_img, grid, key, radius)
                        final_img_rgb = cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB)
                        
                        results_data.append({
                            "filename": uploaded_file.name,
                            "total_questions": total_ques,
                            "detected_key": key,
                            "processed_image": final_img_rgb
                        })
                    except Exception as e:
                        st.warning(f"Error processing {uploaded_file.name}: {e}")

                    progress_bar.progress((i + 1) / len(uploaded_files))

                st.session_state['sessions'][session_name] = {"results": results_data}
                status_text.text("Done!")
                st.success(f"Processed {len(results_data)} sheets!")

    # --- Page 3: Results (Updated with Excel Export) ---
    elif page == "Results":
        st.title("📑 Assessment Results")
        
        if not st.session_state['sessions']:
            st.warning("No sessions found.")
        else:
            session_names = list(st.session_state['sessions'].keys())
            selected_session = st.selectbox("Select Session", session_names)
            
            session_data = st.session_state['sessions'][selected_session]
            results = session_data['results']
            
            if not results:
                st.write("No valid data in this session.")
            else:
                # 1. Prepare Data for Excel
                # We want a format where: Row = Student, Columns = Filename, Total, Q1, Q2, Q3...
                
                detailed_rows = []
                for res in results:
                    row_data = {
                        "Filename": res['filename'],
                        "Total Questions": res['total_questions'],
                        "Questions Attempted": sum(1 for v in res['detected_key'].values() if v > 0)
                    }
                    # Add individual question columns (Q1, Q2, Q3...)
                    # detected_key keys are 1, 2, 3...
                    for q_num, ans in res['detected_key'].items():
                        # Convert number to letter (1=A, 2=B...) or keep as number
                        # If ans is -1 (multiple) or 0 (empty), leave as is or label 'ERR'
                        if ans > 0:
                            ans_letter = chr(64 + ans) # 1->A, 2->B
                        elif ans == -1:
                            ans_letter = "MULTIPLE"
                        else:
                            ans_letter = "EMPTY"
                        row_data[f"Q{q_num}"] = ans_letter
                    
                    detailed_rows.append(row_data)

                df_detailed = pd.DataFrame(detailed_rows)

                # 2. Display Overview Metrics
                st.subheader("Session Overview")
                st.dataframe(df_detailed[["Filename", "Total Questions", "Questions Attempted"]], use_container_width=True)

                # 3. Download Button
                st.subheader("📥 Export Data")
                excel_data = convert_df_to_excel(df_detailed)
                
                st.download_button(
                    label="Download Results as Excel (.xlsx)",
                    data=excel_data,
                    file_name=f"{selected_session}_results.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

                st.divider()
                
                # 4. Visual Inspection
                st.subheader("🔍 Visual Inspection")
                selected_file = st.selectbox("View OMR Sheet", [r['filename'] for r in results])
                detail_data = next(item for item in results if item["filename"] == selected_file)
                
                col1, col2 = st.columns([1, 1])
                with col1:
                    st.image(detail_data['processed_image'], caption="Processed Sheet", use_container_width=True)
                with col2:
                    st.write("### Raw Data")
                    st.json(detail_data['detected_key'])

if __name__ == "__main__":
    main()
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/check-plagiarism"


def main():
    st.title("AI-Based Plagiarism Checker")
    st.write("This frontend calls a FastAPI backend to perform plagiarism checking.")

    text = st.text_area("Enter text:", height=200)

    if st.button("Check for Plagiarism"):
        if not text.strip():
            st.warning("Please enter some text to check.")
            return

        with st.spinner("Sending text to backend..."):
            try:
                response = requests.post(API_URL, json={"text": text.strip()}, timeout=20)
                response.raise_for_status()
                data = response.json()
            except requests.RequestException as exc:
                st.error(f"Unable to reach API: {exc}")
                return
            except ValueError:
                st.error("Invalid response from server.")
                return

        if data.get("plagiarism"):
            st.warning("⚠ Plagiarism Detected")
            st.write("Matches found:")
            for match in data.get("matches", []):
                st.write(f"- Sentence: {match['sentence']}")
                st.write(f"  Similarity: {match['similarity'] * 100:.2f}%")
                st.write(f"  Confidence: {match['confidence'] * 100:.2f}%")
                st.write("---")
        else:
            st.success("✅ No plagiarism detected")

        st.subheader("Backend info")
        st.write(f"Device: {data.get('device')}")
        st.write(f"Response time: {data.get('response_time_seconds')} seconds")
        st.write(f"Dataset size: {data.get('dataset_size')}")


if __name__ == "__main__":
    main()

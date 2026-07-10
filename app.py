import streamlit as st
from transformers import pipeline

# 1. Page configuration and title
st.set_page_config(page_title="AI Sentiment Analyzer", page_icon="🧠")
st.title("Applied AI Sentiment Analyzer")
st.write("Paste a product review, a tweet, or any text below, and the AI will instantly detect its emotional tone.")

# 2. Load the sentiment analysis model from Hugging Face (Cached for speed)
@st.cache_resource
def load_model():
    return pipeline("sentiment-analysis")

analyzer = load_model()

# 3. User Input Box
user_text = st.text_area("Enter your text here to analyze:", height=150)

# 4. Process and Display the Sentiment Analysis
if st.button("Analyze Tone"):
    if user_text.strip() == "":
        st.warning("Please enter some text first!")
    else:
        with st.spinner("The AI is analyzing the emotional tone of your text..."):
            # Run the AI pipeline
            result = analyzer(user_text)
            label = result[0]['label']
            score = result[0]['score']
            
            # Show the final output cleanly
            st.success("Analysis Complete!")
            st.subheader(f"Detected Emotion: {label}")
            st.write(f"**AI Confidence Level:** {score * 100:.2f}%")
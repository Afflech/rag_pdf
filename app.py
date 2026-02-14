import streamlit as st
from rag.pipeline import RAGPipeline

@st.cache_resource
def load_rag():
    return RAGPipeline("YOLOv10_Tutorials.pdf")

rag = load_rag()

st.title("RAG Chatbot")

query = st.text_input("Nhập câu hỏi")
    
if query:
    answer = rag.ask(query)
    st.write(answer)

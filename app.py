import os
from dotenv import load_dotenv
import streamlit as st
from PyPDF2 import PdfReader

# Vector store
from langchain_community.vectorstores import FAISS

# Chains (new structure) - deprecated import removed (not available in this env)
# Prompt templates (removed import to avoid missing module in this env)

# Google Gemini integration
import google.generativeai as genai
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI

# Text splitting (local fallback instead of langchain.text_splitter)

# Load environment variables
load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def get_pdf_text(pdf_doc):
    text=""
    for pdf in pdf_doc:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text
def get_text_chunks(text, chunk_size=10000, chunk_overlap=1000):
    if not text:
        return []
    chunks = []
    text_len = len(text)
    start = 0
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end]
        # avoid splitting in the middle of a word when possible
        if end < text_len:
            last_space = chunk.rfind(' ')
            if last_space > 0:
                chunk = chunk[:last_space]
                end = start + last_space
        chunks.append(chunk.strip())
        start = end - chunk_overlap
        if start < 0:
            start = 0
        if start >= text_len:
            break
    return chunks

def get_vector_store(chunks):
    embeddings=GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store=FAISS.from_texts(chunks,embeddings)
    vector_store.save_local("faiss_index")
    return vector_store
    
def get_conversational_chain():
    # The previous LangChain "stuff" chain import isn't available in this
    # environment. We keep a placeholder so the app can run; actual LLM
    # invocation can be added once a compatible LangChain/LLM wrapper is
    # installed.
    return None

def user_input(user_question):
    embeddings=GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    new_db=FAISS.load_local("faiss_index",embeddings)
    docs=new_db.similarity_search(user_question)

    # Build a simple combined context from retrieved documents as a fallback
    context = "\n\n".join([getattr(d, "page_content", str(d)) for d in docs])
    prompt = (
        "Use the following pieces of context to answer the question at the end. "
        "If you don't know the answer, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {user_question}\nAnswer:"
    )

    # Fallback behavior: show retrieved context and the combined prompt.
    # Replace this with an LLM call when ready.
    st.write("---- Retrieved context ----")
    st.write(context)
    st.write("---- Combined prompt (send to LLM) ----")
    st.write(prompt)
    print(prompt)
    
def main():
    st.set_page_config(page_title="chat with your multiple PDF")
    st.header("chat with your multiple PDF")
    
    user_question=st.text_input("ask a question about your PDF files")  
    
    if user_question:
        user_input(user_question)
        
    with st.sidebar:
        st.title("Menu")
        pdf_doc=st.file_uploader("upload your PDF files",type=["pdf"],accept_multiple_files=True)
        if st.button("submit and Process"):
            with st.spinner("Processing..."):
                raw_text=get_pdf_text(pdf_doc)
                chunks=get_text_chunks(raw_text)
                get_vector_store(chunks)
                st.success("Processing completed!")
                    
if __name__=="__main__":
    main()
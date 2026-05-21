import streamlit as st
import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline # Corrected import path

from transformers import pipeline
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 PDF RAG Chatbot using Hugging Face")
st.write("Upload a PDF and ask questions from it.")

# ============================================
# FILE UPLOAD
# ============================================

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type="pdf"
)

# ============================================
# LOAD EMBEDDING MODEL
# ============================================

@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embedding_model = load_embedding_model()

# ============================================
# LOAD LLM
# ============================================

@st.cache_resource
def load_llm():

    pipe = pipeline(
        "text-generation",
        model="google/flan-t5-base",
        max_new_tokens=256,
        temperature=0.3
    )

    llm = HuggingFacePipeline(pipeline=pipe)

    return llm

llm = load_llm()

# ============================================
# CUSTOM PROMPT
# ============================================

custom_prompt = PromptTemplate(
    template="""
You are an intelligent AI assistant.

Use the following context to answer the question.

RULES:
1. First prioritize answering from the provided context.
2. If the answer is clearly available in the context, answer only from the context.
3. If the context is insufficient or incomplete, then use your general reasoning and knowledge.
4. Do not hallucinate facts.
5. Keep answers concise and accurate.

Context:
{context}

Question:
{question}

Answer:
""",
    input_variables=["context", "question"]
)

# ============================================
# PROCESS PDF
# ============================================

if uploaded_file:

    with st.spinner("Processing PDF..."):

        # Save uploaded PDF temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            pdf_path = tmp_file.name

        # Load PDF
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        st.success(f"Loaded {len(documents)} pages.")

        # Split text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        docs = text_splitter.split_documents(documents)

        st.success(f"Created {len(docs)} chunks.")

        # Create Vector Store
        vectorstore = Chroma.from_documents(
            documents=docs,
            embedding=embedding_model,
            persist_directory="./chroma_db"
        )

        retriever = vectorstore.as_retriever(
            search_kwargs={"k": 3}
        )

        # QA Chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever,
            chain_type="stuff",
            chain_type_kwargs={
                "prompt": custom_prompt
            }
        )

    # ============================================
    # CHAT SECTION
    # ============================================

    st.subheader("💬 Ask Questions")

    user_question = st.text_input(
        "Enter your question"
    )

    if user_question:

        with st.spinner("Generating Answer..."):

            response = qa_chain.run(user_question)

            st.markdown("### ✅ Answer")
            st.write(response)
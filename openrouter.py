import os
import pytesseract
from PIL import Image
from PyPDF2 import PdfReader
from docx import Document

import streamlit as st
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.chat_models import ChatOpenAI

# === OpenRouter credentials & model ===
OPENROUTER_API_KEY = ""
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "deepseek/deepseek-chat-v3-0324:free"

# Set env variables
os.environ["OPENAI_API_KEY"] = OPENROUTER_API_KEY
os.environ["OPENAI_BASE_URL"] = OPENROUTER_BASE_URL

# === Load text from files ===
def extract_text(file):
    ext = file.name.split('.')[-1].lower()
    if ext == 'pdf':
        reader = PdfReader(file)
        return "\n".join([page.extract_text() or '' for page in reader.pages])
    elif ext == 'docx':
        doc = Document(file)
        return "\n".join([p.text for p in doc.paragraphs])
    elif ext in ['jpg', 'jpeg', 'png']:
        image = Image.open(file)
        return pytesseract.image_to_string(image)
    elif ext == 'txt':
        return file.read().decode('utf-8')
    else:
        return ""

# === Create vector store ===
@st.cache_resource
def get_vector_store(all_text):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    documents = splitter.create_documents([all_text])
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(documents, embeddings)

# === Create QA Chain ===
def setup_chat_chain(vector_store):
    llm = ChatOpenAI(
        openai_api_key=OPENROUTER_API_KEY,
        openai_api_base=OPENROUTER_BASE_URL,
        model_name=OPENROUTER_MODEL,
        temperature=0.7
    )
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        memory=memory
    )

# === Streamlit UI ===
def main():
    st.set_page_config(page_title="Chat with Docs via OpenRouter", layout="wide")
    st.title("📚 Chat with Documents (OpenRouter-powered)")

    uploaded_files = st.file_uploader("Upload documents (PDF, DOCX, TXT, Images)", accept_multiple_files=True)

    if uploaded_files:
        all_text = ""
        for file in uploaded_files:
            try:
                text = extract_text(file)
                all_text += text + "\n"
                st.success(f"✅ Loaded: {file.name}")
            except Exception as e:
                st.error(f"❌ Failed to load {file.name}: {e}")

        with st.spinner("Indexing documents..."):
            vector_store = get_vector_store(all_text)
            qa_chain = setup_chat_chain(vector_store)
            st.session_state.qa_chain = qa_chain
            st.success("✅ Ready to chat!")

    if "qa_chain" in st.session_state:
        user_input = st.text_input("💬 Ask something:")
        if user_input:
            with st.spinner("Thinking..."):
                result = st.session_state.qa_chain.run(user_input)
                st.markdown(f"**🤖 Answer:** {result}")

if __name__ == "__main__":
    main()

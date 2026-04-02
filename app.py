import os
import pytesseract
from PIL import Image
from PyPDF2 import PdfReader
from docx import Document
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.llms import Ollama
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# Set model name
OLLAMA_MODEL = "llama3.2:latest"  # or "deepseek-r1:8b"

# Load text from various file formats
def load_file(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.pdf':
        reader = PdfReader(file_path)
        return "\n".join(page.extract_text() or '' for page in reader.pages)
    elif ext == '.docx':
        doc = Document(file_path)
        return "\n".join(paragraph.text for paragraph in doc.paragraphs)
    elif ext in ['.jpg', '.jpeg', '.png']:
        image = Image.open(file_path)
        return pytesseract.image_to_string(image)
    elif ext == '.txt':
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")

# Create vector store
def create_vector_store(texts):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.create_documents([texts])
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.from_documents(docs, embeddings)

# Create retrieval QA chain
def create_qa_chain(vector_store):
    llm = Ollama(model=OLLAMA_MODEL)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(),
        memory=memory
    )

# Chat loop
def chat_with_docs(chain):
    print("You can now ask questions about the documents. Type 'exit' to quit.")
    while True:
        query = input("\nYou: ")
        if query.lower() in ['exit', 'quit']:
            break
        response = chain.run(query)
        print(f"\n🤖: {response}")

# Main
def main():
    folder = input("Enter folder path with documents: ")
    all_texts = []
    for file in os.listdir(folder):
        path = os.path.join(folder, file)
        try:
            content = load_file(path)
            all_texts.append(content)
            print(f"Loaded: {file}")
        except Exception as e:
            print(f"Failed to load {file}: {e}")

    full_text = "\n".join(all_texts)
    vector_store = create_vector_store(full_text)
    chain = create_qa_chain(vector_store)
    chat_with_docs(chain)

if __name__ == "__main__":
    main()

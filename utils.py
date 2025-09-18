import os
import fitz  # PyMuPDF
import logging
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInstructEmbeddings

from langchain.prompts import PromptTemplate
from langchain.chains.question_answering import load_qa_chain
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

def get_llm():
    """Initializes and returns the Google Gemini LLM instance."""
    load_dotenv()
    google_api_key = os.getenv("GOOGLE_API_KEY")
    
    if not google_api_key:
        logging.error("GOOGLE_API_KEY is not set in the environment.")
        return None

    try:
        # For more details on parameters, see the LangChain documentation for GoogleGenAI
        llm = ChatGoogleGenerativeAI(
            model="models/gemini-1.5-pro-latest",
            google_api_key=google_api_key,
            temperature=0.1,
            # convert_system_message_to_human=True # Uncomment if you face issues with system prompts
        )
    except Exception as e:
        logging.error(f"Error initializing Google Gemini LLM: {e}")
        return None
        
    return llm

def get_pdf_text(pdf_docs):
    """
    Extracts text from a list of uploaded PDF files.
    Uses PyMuPDF for efficient and accurate text extraction.
    """
    text = ""
    for pdf in pdf_docs:
        # PyMuPDF needs bytes, so we read the uploaded file
        try:
            # Use a context manager for safe file handling
            with fitz.open(stream=pdf.read(), filetype="pdf") as pdf_stream:
                for page in pdf_stream:
                    text += page.get_text()
        except Exception as e:
            logging.error(f"Error processing PDF file {pdf.name}: {e}")
    return text

def get_text_chunks(text):
    """Splits the given text into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    """
    Creates a FAISS vector store from text chunks using SentenceTransformers embeddings.
    """
    # Uses a high-quality instruction-following model for embeddings
    embeddings = HuggingFaceInstructEmbeddings(model_name="hkunlp/instructor-large")
    vector_store = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vector_store

def get_conversational_chain(llm):
    """Creates a question-answering chain with a custom prompt."""
    prompt_template = """
    You are StudyMate, an AI assistant for students. Your task is to answer the question as detailed as possible based on the provided context.
    If the answer is not in the provided context, just say, "The answer is not available in the provided documents." Do not provide a wrong answer.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    prompt = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )
    chain = load_qa_chain(llm, chain_type="stuff", prompt=prompt)
    return chain

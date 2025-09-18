import streamlit as st
from dotenv import load_dotenv
import os
import logging
from utils import (
    get_pdf_text,
    get_text_chunks,
    get_vector_store,
    get_conversational_chain,
    get_llm
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def user_input(user_question):
    """
    Handles user input, performs similarity search, and gets the response from the LLM.
    """
    if "vector_store" not in st.session_state or not st.session_state.vector_store:
        st.error("Please upload and process your PDF documents first.")
        return

    try:
        with st.spinner("Searching for the answer..."):
            # 1. Perform similarity search to get relevant chunks
            # Be specific with `k` to control the amount of context
            relevant_docs = st.session_state.vector_store.similarity_search(user_question, k=4)

            # 2. Get the conversational chain and run it
            chain = get_conversational_chain(st.session_state.llm)
            # Set return_only_outputs to False to get source documents
            response = chain({"input_documents": relevant_docs, "question": user_question}, return_only_outputs=False)
        
        # 3. Display the answer and sources
        st.write("### Answer")
        st.write(response["output_text"])

        # 4. Display the source documents in an expander
        with st.expander("View Sources"):
            st.write("The answer was generated based on the following text chunks from your documents:")
            for doc in response["input_documents"]:
                st.info(doc.page_content)

    except Exception as e:
        st.error(f"An error occurred: {e}")

def main():
    """
    Main function to set up the Streamlit app interface and logic.
    """
    load_dotenv()
    st.set_page_config(page_title="StudyMate", page_icon="📚")
    
    st.title("StudyMate: AI-Powered Q&A for Your PDFs 📚")
    st.write("Welcome! Upload your academic PDFs, and ask any question about their content.")

    # Initialize session state for LLM and vector store
    if "llm" not in st.session_state:
        # The get_llm function will now handle API key loading from .env
        llm_instance = get_llm()
        if not llm_instance:
            st.error("Failed to initialize the language model. Please check your `GOOGLE_API_KEY` in the `.env` file and your network connection.")
            return
        st.session_state.llm = llm_instance
    
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None

    with st.sidebar:
        st.header("Your Documents")
        pdf_docs = st.file_uploader("Upload your PDF files here and click on 'Process'", accept_multiple_files=True, type="pdf")
        
        if st.button("Process Documents"):
            if pdf_docs:
                try:
                    with st.spinner("Processing your documents... This may take a moment."):
                        # 1. Extract text from PDFs
                        raw_text = get_pdf_text(pdf_docs)
                        if not raw_text:
                            st.error("Could not extract text from the PDF(s). They might be empty, corrupted, or image-based.")
                            return
                        
                        # 2. Split text into chunks
                        text_chunks = get_text_chunks(raw_text)
                        
                        # 3. Create and save vector store
                        # This step can be slow the first time as it downloads the embedding model.
                        st.info("Creating a searchable vector store. This might take a few minutes on the first run...")
                        st.session_state.vector_store = get_vector_store(text_chunks)
                        
                    st.success("Processing complete! You can now ask questions.")
                except Exception as e:
                    logging.error(f"Failed to process documents: {e}")
                    st.error(f"An error occurred during document processing: {e}")
            else:
                st.warning("Please upload at least one PDF file.")

    st.header("Ask a Question")
    user_question = st.text_input("What would you like to know from your documents?")

    if user_question:
        user_input(user_question)

if __name__ == "__main__":
    main()

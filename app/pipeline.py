from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import TokenTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from app.utils import  download_pdf_from_url
import os

load_dotenv()

class RAGPipeline:
    def __init__(self, pdf_source: str):
        self.pdf_path = self._resolve_pdf_source(pdf_source)

        self.pdf_name = os.path.splitext(os.path.basename(self.pdf_path))[0]

        loader = PyPDFLoader(self.pdf_path)
        docs = loader.load()

        splitter = TokenTextSplitter(
            encoding_name="cl100k_base",
            chunk_size=200,
            chunk_overlap=40
        )

        docs_split = splitter.split_documents(docs)

        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

        persist_dir = f"./db/{self.pdf_name}_db"

        self.vectorstore = Chroma.from_documents(
            documents=docs_split,
            embedding=embeddings,
            persist_directory=persist_dir
        )

        retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3, "lambda_mult": 0.7}
        )

        prompt_s = SystemMessagePromptTemplate.from_template(
            "You will receive a question from a customers making enquiries about Klarnow. Answer ONLY using the provided context."
        )

        prompt_h = HumanMessagePromptTemplate.from_template(
            """This is the question:
            {question}

            This is the context:
            {context}"""
        )

        template = ChatPromptTemplate.from_messages([prompt_s, prompt_h])

        llm = ChatOpenAI(model="gpt-4", temperature=0)

        self.chain = (
            {"context": retriever, "question": RunnablePassthrough()}
            | template
            | llm
            | StrOutputParser()
        )
        
    def _resolve_pdf_source(self, pdf_source: str) -> str:
        if pdf_source.startswith("http://") or pdf_source.startswith("https://"):
            return download_pdf_from_url(pdf_source)
        return pdf_source 
    
    def ask(self, question: str):
        return self.chain.invoke(question)

    def stream(self, question: str):
        return self.chain.stream(question)

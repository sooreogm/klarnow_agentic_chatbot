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

    def __init__(self, pdf_source: str, system_prompt: str):
        self.pdf_path = self._resolve_pdf_source(pdf_source)
        self.system_prompt = system_prompt

        self.pdf_name = os.path.splitext(os.path.basename(self.pdf_path))[0]

        # Load and split
        loader = PyPDFLoader(self.pdf_path)
        docs = loader.load()

        splitter = TokenTextSplitter(
            encoding_name="cl100k_base",
            chunk_size=200,
            chunk_overlap=40
        )

        docs_split = splitter.split_documents(docs)

        # Embeddings
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

        persist_dir = f"./db/{self.pdf_name}_db"

        self.vectorstore = Chroma.from_documents(
            documents=docs_split,
            embedding=embeddings,
            persist_directory=persist_dir
        )

        # Model for final generation
        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0,
            streaming=True
        )


    def _resolve_pdf_source(self, pdf_source: str) -> str:
        if pdf_source.startswith("http://") or pdf_source.startswith("https://"):
            return download_pdf_from_url(pdf_source)
        return pdf_source


    # -------------------------------------------------------------
    #               * Streaming Retriever *
    # -------------------------------------------------------------
    def _stream_retrieve(self, query: str, k: int = 3):
        """
        Yields chunks immediately as they are fetched from Chroma.
        Returns an iterator of (content, metadata).
        """
        embedding_fn = self.vectorstore._embedding_function
        query_emb = embedding_fn.embed_query(query)

        results = self.vectorstore._collection.query(
            query_embeddings=[query_emb],
            n_results=k,
            include=["documents", "metadatas"]
        )

        docs = results["documents"][0]
        metas = results["metadatas"][0]

        for content, meta in zip(docs, metas):
            yield content, meta


    # -------------------------------------------------------------
    #                  Non-streaming "ask" method
    # -------------------------------------------------------------
    def ask(self, question: str) -> str:
        """
        For completeness: retrieve all chunks, then get LLM answer non-streamed.
        """
        retrieved = list(self._stream_retrieve(question))

        context_text = "\n\n".join([c for c, _ in retrieved])

        prompt = f"""
        {self.system_prompt}

        Context:
        {context_text}

        Question:
        {question}
        """

        result = ""
        for chunk in self.llm.stream(prompt):
            if chunk.content:
                result += chunk.content

        return result


    # -------------------------------------------------------------
    #                 * FULL STREAMING PIPELINE *
    # -------------------------------------------------------------
    def stream(self, question: str):
        """
        Yields:
            {"type": "chunk", "data": "..."}
            {"type": "token", "data": "..."}
            {"type": "final", "data": "..."}
        """

        # Step 1: stream retrieval chunks
        retrieved_contexts = []
        for content, meta in self._stream_retrieve(question):
            retrieved_contexts.append(content)
            yield {
                "type": "chunk",
                "data": content,
                "metadata": meta
            }

        # Build final prompt
        context_text = "\n\n".join(retrieved_contexts)

        prompt = f"""
        {self.system_prompt}

        Context:
        {context_text}

        Question:
        {question}
        """

        # Step 2: stream LLM tokens
        final_answer_parts = []

        for chunk in self.llm.stream(prompt):
            if chunk.content:
                final_answer_parts.append(chunk.content)
                yield {"type": "token", "data": chunk.content}

        # Step 3: emit final consolidated answer
        final_answer = "".join(final_answer_parts)
        yield {"type": "final", "data": final_answer}
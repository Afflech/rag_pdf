import os
from rag.loader import load_documents
from rag.vectorstore import build_vectorstore, load_vectorstore
from rag.llm import load_llm
from rag.chain import build_chain

class RAGPipeline:
    def __init__(self, file_path):
        if not os.path.exists("data/chroma"):
            docs = load_documents(file_path)
            self.vectordb = build_vectorstore(docs)
        else:
            self.vectordb = load_vectorstore()

        self.retriever = self.vectordb.as_retriever()
        self.llm = load_llm()
        self.chain = build_chain(self.retriever, self.llm)

    def ask(self, question):
        output = self.chain.invoke(question)
        return output.split("Answer:")[-1].strip()

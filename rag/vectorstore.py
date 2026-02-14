from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_chroma import Chroma

def build_vectorstore(documents, persist_directory="data/chroma"):
    embedding = HuggingFaceEmbeddings(
        model_name="bkai-foundation-models/vietnamese-bi-encoder"
    )

    splitter = SemanticChunker(
        embeddings=embedding,
        buffer_size=1,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=95,
        min_chunk_size=500,
        add_start_index=True
    )

    docs = splitter.split_documents(documents)

    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embedding,
        persist_directory=persist_directory
    )

    vectordb.persist()
    return vectordb


def load_vectorstore(persist_directory="data/chroma"):
    embedding = HuggingFaceEmbeddings(
        model_name="bkai-foundation-models/vietnamese-bi-encoder"
    )

    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding
    )

import os
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

def load_text(path="speech.txt"):
    with open(path, "r", encoding="utf-8") as file:
        return file.read()

text = load_text()

splitter = CharacterTextSplitter(
    separator="\n",
    chunk_size=300,
    chunk_overlap=50,
)

chunks = splitter.split_text(text)
print(f"Total chunks created: {len(chunks)}")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectordb = Chroma.from_texts(chunks, embedding_model)
retriever = vectordb.as_retriever(search_kwargs={"k": 3})

llm = Ollama(model="mistral")

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"
)

print("\nAmbedkar Speech Q&A System Ready!")
print("Type 'exit' to quit.\n")

while True:
    query = input("Ask a question: ")

    if query.lower().strip() == "exit":
        print("Exiting...")
        break

    answer = qa.run(query)
    print("\nAnswer:", answer, "\n")

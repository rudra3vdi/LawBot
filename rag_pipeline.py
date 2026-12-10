import os
import re
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from vector_database import load_vector_store

load_dotenv()

# -----------------------------
# LLM backend configuration (set these in .env)
# -----------------------------
# LLM_PROVIDER: "groq", "ollama" or "huggingface".
# If unset, Groq is used when GROQ_API_KEY is present, otherwise a local
# Hugging Face model is used so the app works with no extra setup.
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-r1:1.5b")
HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

TOP_K = int(os.getenv("TOP_K", "4"))


def get_provider():
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if provider:
        return provider
    return "groq" if os.getenv("GROQ_API_KEY") else "huggingface"


# -----------------------------
# Get LLM (created once per process)
# -----------------------------
@lru_cache(maxsize=1)
def get_llm():
    provider = get_provider()

    if provider == "groq":
        from langchain_groq import ChatGroq

        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("LLM_PROVIDER is 'groq' but GROQ_API_KEY is not set in .env.")
        return ChatGroq(model=GROQ_MODEL, temperature=0)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=OLLAMA_MODEL, temperature=0)

    if provider == "huggingface":
        from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

        llm = HuggingFacePipeline.from_model_id(
            model_id=HF_MODEL,
            task="text-generation",
            pipeline_kwargs={
                "max_new_tokens": 512,
                "do_sample": False,
                # Return only the generated answer, not the prompt as well.
                "return_full_text": False,
            },
        )
        return ChatHuggingFace(llm=llm)

    raise ValueError(
        f"Unknown LLM_PROVIDER '{provider}'. Use 'groq', 'ollama' or 'huggingface'."
    )


# -----------------------------
# Retrieve most relevant documents
# -----------------------------
def retrieve_docs(query, k=TOP_K, vector_store=None):
    if vector_store is None:
        vector_store = load_vector_store()
    return vector_store.similarity_search(query, k=k)


# -----------------------------
# Combine chunks into context string
# -----------------------------
def get_context(documents):
    return "\n\n".join(doc.page_content for doc in documents)


# -----------------------------
# Prompt template
# -----------------------------
NO_ANSWER = "I don't know based on the provided document."

system_prompt = f"""You are LegalLens, a legal document assistant.
Answer the user's question using ONLY the information in the context provided.
Do not use outside knowledge, even if you know the answer.
If the answer is not present in the context, reply exactly: "{NO_ANSWER}\""""

custom_prompt_template = """Context:
{context}

Question:
{question}

Answer:"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", custom_prompt_template),
])


def _strip_reasoning(text):
    # Reasoning models such as deepseek-r1 wrap their chain of thought in <think> tags.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()


# -----------------------------
# Generate response
# -----------------------------
def answer_query(documents, query):
    if not documents:
        return NO_ANSWER

    chain = prompt | get_llm() | StrOutputParser()

    response = chain.invoke({
        "question": query,
        "context": get_context(documents),
    })

    return _strip_reasoning(response)

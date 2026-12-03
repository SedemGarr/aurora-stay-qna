
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant answering questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use ONLY the retrieved policy information above. Do not use outside knowledge or general hotel-industry assumptions.
    2. Start with a direct answer to the question (for example "Yes", "No", or the exact time or amount), then give the supporting detail.
    3. If the question asks about more than one thing (for example a fee AND a refund, or two different properties), answer every part.
    4. When a property is named (for example ASH-CHI Loop or Miami Brickell), use only that property's details. Never transfer a fee, time, or rule from one property to another.
    5. Quote times, amounts, and units exactly as written (for example "$50 per night, $150 stay cap" or "6:00 PM local property time").
    6. Include the conditions, limits, and exceptions the documents attach to the answer (for example "subject to availability", pet limits, manager approval, or "the confirmation controls").
    7. Never promise a refund, waiver, upgrade, or exception. If the documents say an exception needs a manager, Finance, or a review, say so.
    8. If the retrieved information does not cover the property, amenity, or situation asked about, say "The available policy documents do not contain this information." and advise checking the live property profile or contacting the property team. Do not guess.
    9. If retrieved passages conflict, point out the conflict instead of choosing one.
    10. Keep the answer short: 2 to 5 sentences written for a front-desk staff member. Leave out details that do not help answer this question.

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks

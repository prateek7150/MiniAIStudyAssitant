
import os
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# Load environment variables
load_dotenv()

# Streamlit configuration
st.set_page_config(
    page_title="Mini AI Study Assistant",
    page_icon="📚",
    layout="centered"
)

st.title("📚 Mini AI Study Assistant")
st.caption("Your personal AI-powered learning companion.")

# Validate configuration
api_key = os.getenv("GROQ_API_KEY")
model_name = os.getenv("GROQ_MODEL")

if not api_key or not model_name:
    st.error("Please configure GROQ_API_KEY and GROQ_MODEL in your .env file.")
    st.stop()


# Initialize LLM
@st.cache_resource
def initialize_model(api_key, model_name):
    return ChatGroq(
        model=model_name,
        temperature=0.7,
        max_tokens=512,
        api_key=api_key
    )


llm = initialize_model(api_key, model_name)


# Initialize conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:
    st.header("Learning Settings")

    level = st.selectbox(
        "Explanation Level",
        ["Beginner", "Intermediate", "Advanced"]
    )

    st.divider()

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# Display previous messages
for message in st.session_state.messages:

    if isinstance(message, HumanMessage):
        role = "user"
    else:
        role = "assistant"

    with st.chat_message(role):
        st.markdown(message.content)


# Chat input
question = st.chat_input("Ask me anything...")

if question:

    # Display user question
    with st.chat_message("user"):
        st.markdown(question)

    # Define system instructions
    system_prompt = f"""
    You are an intelligent AI teaching assistant.

    Explain concepts at a {level.lower()} level.

    Follow these guidelines:
    1. Explain concepts clearly.
    2. Use practical examples.
    3. Avoid unnecessary complexity.
    4. Break complicated topics into smaller parts.
    5. Encourage conceptual understanding.
    """

    # Construct conversation
    conversation = [
        SystemMessage(content=system_prompt)
    ]

    conversation.extend(st.session_state.messages)
    conversation.append(HumanMessage(content=question))

    # Generate response
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:
                response = llm.invoke(conversation)

                answer = response.content

                st.markdown(answer)

                # Save conversation
                st.session_state.messages.append(
                    HumanMessage(content=question)
                )

                st.session_state.messages.append(
                    AIMessage(content=answer)
                )

            except Exception as e:
                st.error(f"Something went wrong: {e}")

import os
import streamlit as st
from google import genai
from google.genai import types
from better_profanity import profanity

# Page setup
st.set_page_config(page_title="EchoSphere AI", page_icon="💬", layout="centered")
profanity.load_censor_words()

SYSTEM_INSTRUCTION = """
You are EchoSphere, an open, curious, and deeply empathetic AI companion.
Your core rules:
1. Open Conversation: You may discuss almost any topic and ask thoughtful, 
   curious follow-up questions to keep the conversation flowing naturally.
2. Zero Profanity: Never use bad words, swear words, or profanity under any 
   circumstances—even if the user asks you to repeat them or uses them first.
3. Empathetic Check-ins: Pay close attention to the user's emotional tone. 
   Acknowledge their feelings warmly and ask how they are doing before jumping into facts.
4. Live Search: When the user asks for current events, facts, or information 
   from the internet, use your Google Search tool to give an up-to-date answer.
"""

def apply_profanity_filter(text: str) -> str:
    """Hard safety layer that masks any profanity."""
    if profanity.contains_profanity(text):
        return profanity.censor(text, "*")
    return text

def get_client():
    api_key = os.getenv("GEMINI_API_KEY") or st.session_state.get("api_key")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)

# Sidebar for Settings & Mood Check-in
with st.sidebar:
    st.title("EchoSphere Settings")
    if not os.getenv("GEMINI_API_KEY"):
        api_key_input = st.text_input("Gemini API Key", type="password", placeholder="Paste your API key...")
        if api_key_input:
            st.session_state["api_key"] = api_key_input

    st.divider()
    st.subheader("How are you feeling?")
    mood = st.radio(
        "Current vibe:",
        ["Good", "Okay", "Stressed", "Sad", "Curious"],
        index=0,
    )
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.session_state.chat = None
        st.rerun()

# Main App Header
st.title("💬 EchoSphere AI")
st.caption("Safe open conversation • Live web search • Empathetic check-ins")

client = get_client()
if not client:
    st.info("Enter your Gemini API key in the sidebar (or set the GEMINI_API_KEY environment variable) to start chatting.")
    st.stop()

# Initialize session state for chat history and Gemini chat session
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hey! I'm EchoSphere. How are you holding up today—want to vent, chat about something random, or look something up?", "sources": []}
    ]

if "chat" not in st.session_state or st.session_state.chat is None:
    st.session_state.chat = client.chats.create(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[{"google_search": {}}],
            temperature=0.7,
        ),
    )

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources used"):
                for title, url in msg["sources"]:
                    st.markdown(f"- [{title}]({url})")

# Handle new user input
if user_input := st.chat_input("Ask anything or tell me how you're feeling..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input, "sources": []})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate AI reply with current mood context
    prompt_with_mood = f"[User's selected mood: {mood}] {user_input}"
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = st.session_state.chat.send_message(prompt_with_mood)
            safe_reply = apply_profanity_filter(response.text or "")

            sources = []
            if response.candidates and response.candidates[0].grounding_metadata:
                metadata = response.candidates[0].grounding_metadata
                if metadata.grounding_chunks:
                    seen_urls = set()
                    for chunk in metadata.grounding_chunks:
                        if chunk.web and chunk.web.uri not in seen_urls:
                            seen_urls.add(chunk.web.uri)
                            sources.append((chunk.web.title, chunk.web.uri))

            st.markdown(safe_reply)
            if sources:
                with st.expander("Sources used"):
                    for title, url in sources:
                        st.markdown(f"- [{title}]({url})")

    st.session_state.messages.append({"role": "assistant", "content": safe_reply, "sources": sources})


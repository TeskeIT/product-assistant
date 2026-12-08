"""A chat over the product documents.

    uv run streamlit run src/product_assistant/answer/app.py

Each message goes through rag.ChatSession: a follow-up is rewritten into a standalone
question, searched (Stage 5), answered from five sources, and every quote is checked in
code. The page shows what was searched for, the answer, each claim with its quote and
whether the quote was found, and the sources themselves.
"""

import streamlit as st

from product_assistant.llm import DEFAULT_MODEL, Usage, make_call
from product_assistant.answer.rag import ChatSession, Retriever

MODELS = [DEFAULT_MODEL, "claude-haiku-5-5"]
STATUS = {"answered": "Answered from the documents",
          "partly": "Only partly answered by the documents",
          "not_in_sources": "Not in the documents"}

st.set_page_config(page_title="Product assistant", layout="wide")


@st.cache_resource(show_spinner="Loading the search (embeddings, re-ranker, router)...")
def retriever() -> Retriever:
    return Retriever()


def new_session(model: str) -> None:
    usage = Usage(model)
    st.session_state.update(model=model, usage=usage, messages=[],
                            chat=ChatSession(retriever(), make_call(model, usage)))


def show_answer(result: dict) -> None:
    if result["searched"] != result["asked"]:
        st.caption(f"Searched for: {result['searched']}")
    st.markdown(result["answer"])
    note = STATUS[result["status"]]
    if result["status"] == "answered":
        st.caption(note)
    else:
        st.warning(note)
    for c in result["claims"]:
        source = result["sources"][c["hit"] - 1] if c["hit"] else None
        where = ""
        if source:
            where = source["doc"] + (f", page {source['page']}" if source["page"] else "")
        mark = "✅" if c["status"] == "ok" else "⚠️"
        problem = "" if c["status"] == "ok" else f" — **{c['status']}**"
        st.markdown(f"{mark} [{c['source']}] “{c['quote']}” · {where}{problem}")
    with st.expander("Sources"):
        for s in result["sources"]:
            st.markdown(f"**{s['label']}** {s['context']}")
            st.text(s["text"])


with st.sidebar:
    st.header("Product assistant")
    model = st.selectbox("Model", MODELS, index=0)
    if "chat" not in st.session_state or st.session_state.model != model:
        new_session(model)
    if st.button("New conversation"):
        new_session(model)
    st.caption("Answers come only from the documents, with a checked quote per claim. "
               "Follow-up questions are rewritten into full questions before searching.")
    st.caption(f"This session: {st.session_state.usage}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["text"])
        else:
            show_answer(message["result"])

if question := st.chat_input("Ask about the gloves and wheelchairs"):
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching and answering..."):
            result = st.session_state.chat.ask(question)
        show_answer(result)
    st.session_state.messages.append({"role": "assistant", "result": result})

from __future__ import annotations

import streamlit as st

from contextual_rag.app import ApplicationContainer


@st.cache_resource
def get_container() -> ApplicationContainer:
    return ApplicationContainer()


def main() -> None:
    st.set_page_config(page_title="Hybrid Contextual RAG", page_icon="🤖", layout="wide")

    container = get_container()

    st.title("🤖 Hybrid Contextual RAG Chatbot")

    with st.sidebar:
        st.header("Active Configuration")
        st.info(f"**Generation:**\n{container.config.models.generation_model}")
        st.info(f"**Embedding:**\n{container.config.models.embedding_model}")
        st.info(f"**Reranker:**\n{container.config.models.reranker_model or 'Disabled'}")
        st.info(f"**Vector Store:**\n{container.config.qdrant.collection_name}")
        st.info(f"**Dense Top K:**\n{container.config.retrieval.dense_top_k}")
        st.info(f"**Sparse Top K:**\n{container.config.retrieval.sparse_top_k}")

        st.divider()

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "citations" in message and message["citations"]:
                with st.expander(f"Sources ({len(message['citations'])})"):
                    for idx, citation in enumerate(message["citations"], start=1):
                        st.markdown(
                            f"**{idx}. {citation['title']}** (Chunk {citation['chunk_index']})  \n"
                            f"*{citation['source_path']}*  \n"
                            f"`score: {citation['score']:.3f} | channel: {citation['channel']}`"
                        )

    # React to user input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Display user message in chat message container
        with st.chat_message("user"):
            st.markdown(prompt)

        # Prepare history for the backend
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

        # Add user message to session state
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"), st.spinner("Retrieving evidence and thinking..."):
            try:
                response = container.chatbot.ask(prompt, conversation_history=history)
                st.markdown(response.answer)

                citations = []
                if response.hits:
                    with st.expander(f"Sources ({len(response.hits)})"):
                        for idx, hit in enumerate(response.hits, start=1):
                            citations.append(
                                {
                                    "title": hit.chunk.title,
                                    "source_path": hit.chunk.source_path,
                                    "chunk_index": hit.chunk.chunk_index,
                                    "score": hit.score,
                                    "channel": hit.channel,
                                }
                            )
                            st.markdown(
                                f"**{idx}. {hit.chunk.title}** "
                                f"(Chunk {hit.chunk.chunk_index})  \n"
                                f"*{hit.chunk.source_path}*  \n"
                                f"`score: {hit.score:.3f} | channel: {hit.channel}`"
                            )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "citations": citations,
                    }
                )
            except Exception as e:
                st.error(f"Error generating answer: {e}")


if __name__ == "__main__":
    main()

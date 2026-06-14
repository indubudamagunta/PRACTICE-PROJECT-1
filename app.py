import streamlit as st

from rag import generate_answer, process_urls

# Configure the browser tab before drawing any UI.
st.set_page_config(page_title="Web Research Assistant", layout="wide")

# Streamlit reruns the script on every interaction, so session_state stores
# values that should survive across reruns for the same user session.
if "knowledge_ready" not in st.session_state:
    st.session_state.knowledge_ready = False

# Main page heading and short instruction for the user.
st.title("Web Research Assistant")
st.caption("Add up to three source URLs, build the knowledge base, then ask grounded questions.")


def append_terminal_log(level, message):
    # Keep technical logs in the terminal for the developer/instructor.
    print(f"{level:<7} | {message}")


# The sidebar is used for setup inputs. Students can think of this as
# "Step 1: provide the learning material the assistant should study."
with st.sidebar:
    st.header("Sources")
    st.caption("Paste the pages you want the assistant to use.")
    with st.form("url_form"):
        # These text boxes collect up to three URLs from the user.
        url1 = st.text_input("URL 1", placeholder="https://example.com/article")
        url2 = st.text_input("URL 2", placeholder="https://example.com/report")
        url3 = st.text_input("URL 3", placeholder="https://en.wikipedia.org/wiki/Example")
        # Submitting this form starts the ingestion pipeline in rag.py.
        process_clicked = st.form_submit_button("Build Knowledge Base", use_container_width=True)

# This placeholder lets us update one visible status area as the app works.
status_placeholder = st.empty()

if process_clicked:
    # Remove empty entries and keep only the URLs the user actually provided.
    urls = [u.strip() for u in (url1, url2, url3) if u.strip()]

    if not urls:
        st.session_state.knowledge_ready = False
        status_placeholder.warning("Add at least one URL to continue.")
    else:
        try:
            # process_urls() is a generator that yields progress messages while it works.
            # This lets the UI show friendly status updates during a long operation.
            for status in process_urls(urls, log_callback=append_terminal_log):
                # Map backend steps to simple user-facing messages.
                if status.startswith("Loading:"):
                    status_placeholder.info("Fetching source content...")
                elif status == "Splitting text...":
                    status_placeholder.info("Preparing the knowledge base...")
                elif status == "Resetting vector store...":
                    status_placeholder.info("Refreshing previous source data...")
                elif status == "Adding documents to vector database...":
                    status_placeholder.info("Indexing source content...")
                elif status == "Processing completed.":
                    status_placeholder.success("Knowledge base ready. You can ask questions now.")

            # If ingestion completes, enable the question-answering stage.
            st.session_state.knowledge_ready = True
        except RuntimeError as exc:
            # The backend raises RuntimeError for expected app failures such as
            # missing internet, missing API key, or bad source loading.
            st.session_state.knowledge_ready = False
            append_terminal_log("ERROR", str(exc))
            status_placeholder.error(str(exc))

# Show a simple ready/not-ready state instead of technical details.
if st.session_state.knowledge_ready:
    st.success("Knowledge base ready.")
else:
    st.info("Add URLs in the sidebar and build the knowledge base before asking a question.")

# This is the main interaction area after source processing is done.
with st.container(border=True):
    st.subheader("Ask a Question")
    st.caption("Answers will be based only on the processed source content.")
    with st.form("question_form"):
        # The user types a natural-language question here.
        query = st.text_input(
            "Enter your question",
            placeholder="How is a vector database different from a relational database?",
            label_visibility="collapsed",
        )
        # Submitting this form starts retrieval + answer generation in rag.py.
        ask_clicked = st.form_submit_button("Get Answer", use_container_width=True)

if ask_clicked and query:
    try:
        # generate_answer() retrieves the most relevant chunks from the vector
        # store and sends them to the LLM along with the user question.
        answer, sources = generate_answer(query, log_callback=append_terminal_log)

        st.header("Answer")
        st.write(answer)

        if sources:
            # Show which URLs supported the answer so students can connect
            # retrieval results back to the original sources.
            st.subheader("Sources")
            for source in sources.splitlines():
                st.write(source)
    except RuntimeError as exc:
        append_terminal_log("ERROR", str(exc))
        status_placeholder.error(str(exc))
elif ask_clicked:
    # Guard against empty questions.
    status_placeholder.warning("Enter a question first.")

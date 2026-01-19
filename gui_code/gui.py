import streamlit as st
import threading
import time
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import queue
import hashlib
from langchain_core.messages import AIMessage, ToolMessage

if "AGENT_EVENT_QUEUE" not in st.session_state:
    st.session_state.AGENT_EVENT_QUEUE = queue.Queue()
AGENT_EVENT_QUEUE = st.session_state.AGENT_EVENT_QUEUE

# Track what we've already rendered so we only animate on change
if "rendered_hashes" not in st.session_state:
    st.session_state.rendered_hashes = {}

# Track animation window per message
if "animate_until" not in st.session_state:
    st.session_state.animate_until = {}
ANIM_SECONDS = 1.5

# Track which assistant message should receive artifacts
if "active_assistant_idx" not in st.session_state:
    st.session_state.active_assistant_idx = None


st.markdown(
    """
    <style>
    .chat-offset { margin-top: 40px; }

    @keyframes fadeInOnce {
        from { opacity: 0; transform: translateY(6px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    .fade-in-once {
        animation: fadeInOnce 1.5s ease-out both;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from data_science_agent.agent_code.workbenches.management_and_prep_workbench import (
    ManagementandPrepWorkbench,
)
from data_science_agent.agent_code.agents.manager import ManagerAgent

st.set_page_config(layout="wide")

if "agent" not in st.session_state:
    st.session_state.agent = ManagerAgent(
        management_and_prep_workbench=ManagementandPrepWorkbench(),
        debug_mode=False,
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_artifacts" not in st.session_state:
    st.session_state.chat_artifacts = {}

if "agent_running" not in st.session_state:
    st.session_state.agent_running = False

if "agent_thread" not in st.session_state:
    st.session_state.agent_thread = None

def run_agent_background(agent, prompt):
    try:
        for event in agent.invoke_agent(user_query=prompt):
            AGENT_EVENT_QUEUE.put(event)
    finally:
        AGENT_EVENT_QUEUE.put({"_done": True})


left_col, right_col = st.columns([1, 1.2])

# LEFT COLUMN — DATASETS
with left_col:
    st.subheader("Active Datasets")

    active = st.session_state.agent.return_active_datasets()
    if not active:
        st.info("No datasets loaded yet.")
    else:
        for dataset_id, info in list(active.items()):
            if "plot" in info:
                continue
            st.markdown(f"**{dataset_id}**")
            st.dataframe(info["dataset_df"], height=250)

# RIGHT COLUMN — CHAT
with right_col:
    st.subheader("Agent Chat")
    st.markdown('<div class="chat-offset">', unsafe_allow_html=True)
    chat_container = st.container(height=450)

    latest_sub_agent_tool_call = st.session_state.agent.return_latest_sub_agent_tool_call()

    if st.session_state.messages:
        assistant_msg = st.session_state.messages[-1]
        if latest_sub_agent_tool_call:
            if latest_sub_agent_tool_call[-1] != assistant_msg["content"]:
                assistant_msg["content"] = latest_sub_agent_tool_call[-1]

    while not AGENT_EVENT_QUEUE.empty():
        event = AGENT_EVENT_QUEUE.get()

        if isinstance(event, dict) and "_done" in event:
            assistant_index = st.session_state.active_assistant_idx
            if assistant_index is not None:
                artifacts = st.session_state.agent.return_chat_artifacts()
                if artifacts:
                    st.session_state.chat_artifacts.setdefault(assistant_index, []).extend(artifacts)

            st.session_state.agent_running = False
            st.session_state.active_assistant_idx = None
            continue

        msg = event["message"]

        if isinstance(msg, AIMessage) and msg.tool_calls:
            assistant_msg = st.session_state.messages[-1]
            name = msg.tool_calls[0]["name"]
            if "retrieve" in name:
                assistant_msg["content"] = "I need to retrieve the relevant datasets..."
            elif "standardization" in name:
                assistant_msg["content"] = "Calling the formatting agent.."
            elif "analysis" in name:
                assistant_msg["content"] = "Calling the analysis agent.."
            else:
                assistant_msg["content"] = "Generating visualization..."

        elif isinstance(msg, AIMessage) and msg.content.strip():
            st.session_state.messages[-1]["content"] = msg.content.strip()

    # RENDER CHAT HISTORY
    with chat_container:
        now = time.time()
        for i, m in enumerate(st.session_state.messages):
            with st.chat_message(m["role"]):
                if m["role"] == "assistant":
                    content = m["content"]
                    h = hashlib.sha1(content.encode("utf-8")).hexdigest()
                    prev = st.session_state.rendered_hashes.get(i)

                    if prev != h:
                        st.session_state.animate_until[i] = now + ANIM_SECONDS
                        st.session_state.rendered_hashes[i] = h

                    cls = "fade-in-once" if st.session_state.animate_until.get(i, 0) > now else ""
                    st.markdown(f'<p class="{cls}">{content}</p>', unsafe_allow_html=True)
                else:
                    st.markdown(m["content"])

                for artifact in st.session_state.chat_artifacts.get(i, []):
                    if isinstance(artifact, plt.Figure):
                        with st.expander("View plot"):
                            st.pyplot(artifact, clear_figure=False)

    # USER INPUT
    prompt = st.chat_input("Ask the agent")

    if prompt and not st.session_state.agent_running:
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.messages.append({"role": "assistant", "content": "Working on it…"})
        st.session_state.active_assistant_idx = len(st.session_state.messages) - 1

        # ✅ MINIMAL FIX: CLEAR AGENT ARTIFACT BUFFER HERE
        st.session_state.agent.clear_chat_artifacts()

        while not AGENT_EVENT_QUEUE.empty():
            try:
                AGENT_EVENT_QUEUE.get_nowait()
            except queue.Empty:
                break

        st.session_state.agent_running = True
        thread = threading.Thread(
            target=run_agent_background,
            args=(st.session_state.agent, prompt),
            daemon=True,
        )
        thread.start()
        st.session_state.agent_thread = thread
        st.rerun()

if st.session_state.agent_running:
    time.sleep(0.1)
    st.rerun()
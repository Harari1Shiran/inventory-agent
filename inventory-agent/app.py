"""Streamlit app (starter version). Run: streamlit run app.py

Covers the 8 UI requirements of section 6 and the project-6 screens at a basic level:
- "To order today" table with a checkbox per row, and a "Create draft orders" button
- service level choice (90/95/99%) that recomputes everything
- per-item chart: demand history, with the ROP and current stock
- chat with the agent, sample questions, agent steps in an expander, model choice in the sidebar
"""
import pandas as pd
import streamlit as st

import config
import tools
from agent import run_agent

st.set_page_config(page_title="סוכן ניהול מלאי", layout="wide")
st.markdown("<style>body, .stApp {direction: rtl; text-align: right;}</style>", unsafe_allow_html=True)

SAMPLE_QUESTIONS = [
    "מה צריך להזמין היום?",
    "מה נקודת ההזמנה של SKU-017?",
    "כמה עולה לנו להחזיק את המלאי הנוכחי בשנה?",
    "מה ההמלצה עבור SKU-039?",
    "מה יהיה הביקוש בחודש הבא?",
]

with st.sidebar:
    model_name = st.selectbox("מודל", list(config.MODELS))
    service_level = st.radio("רמת שירות", [0.90, 0.95, 0.99], index=1,
                             format_func=lambda x: f"{int(x * 100)}%")
    if st.button("שיחה חדשה"):
        for k in ("chat", "history", "pending"):
            st.session_state.pop(k, None)
        st.rerun()

st.session_state.setdefault("chat", [])
st.session_state.setdefault("history", [])
st.session_state.setdefault("pending", [])

st.title("סוכן ניהול מלאי והזמנות חוזרות")
tab_order, tab_chat, tab_requests = st.tabs(["להזמנה היום", "שיחה עם הסוכן", "טיוטות הזמנה"])

# ---------- tab 1: today's order list (computed directly by the tool, no model needed) ----------
with tab_order:
    policy = tools.inventory_policy(service_level=service_level)
    df = pd.DataFrame(policy["items_to_order"])
    if df.empty:
        st.success("אין פריטים שצריך להזמין היום.")
    else:
        df["נימוק"] = df.apply(lambda r: f"מלאי+בהזמנה {r.on_hand + r.on_order} ≤ ROP {r.reorder_point}"
                               + ("" if r.reliable else " ⚠️ מעט היסטוריה, הערכה לא אמינה"), axis=1)
        view = df[["sku", "name", "on_hand", "on_order", "reorder_point", "recommended_qty", "נימוק"]].copy()
        view.insert(0, "בחר", True)
        edited = st.data_editor(view, hide_index=True, width="stretch",
                                disabled=[c for c in view.columns if c != "בחר"])
        if st.button("צור טיוטות הזמנה"):
            chosen = edited[edited["בחר"]]
            for _, r in chosen.iterrows():
                tools.draft_purchase_request(r["sku"], int(r["recommended_qty"]), r["נימוק"])
            st.success(f"נוצרו {len(chosen)} טיוטות הזמנה.")

    st.subheader("פירוט פריט")
    sku = st.selectbox("פריט", list(tools.ITEMS))
    p = tools.inventory_policy(sku, service_level)
    hist = pd.DataFrame(tools.DEMAND[sku], columns=["date", "qty"]).set_index("date")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("מלאי + בהזמנה", p["on_hand"] + p["on_order"])
    c2.metric("ROP", p["reorder_point"])
    c3.metric("EOQ", p["eoq"])
    c4.metric("ימי היסטוריה", p["days_with_data"])
    if not p["reliable"]:
        st.warning("לפריט הזה יש מעט היסטוריה. ההערכה לא אמינה.")
    st.caption("ביקוש יומי היסטורי")
    st.line_chart(hist)
    st.caption("מלאי נוכחי מול נקודת ההזמנה")
    st.bar_chart(pd.DataFrame({"כמות": [p["on_hand"] + p["on_order"], p["reorder_point"]]},
                              index=["מלאי + בהזמנה", "ROP"]))

# ---------- tab 2: chat with the agent ----------
with tab_chat:
    cols = st.columns(len(SAMPLE_QUESTIONS))
    clicked = next((q for col, q in zip(cols, SAMPLE_QUESTIONS) if col.button(q)), None)

    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m.get("steps"):
                with st.expander("צעדי הסוכן"):
                    for s in m["steps"]:
                        st.markdown(f"**{s['tool']}** `{s['args']}`")
                        st.json(s["result"], expanded=False)
            if m.get("table") is not None:
                st.dataframe(m["table"], width="stretch")

    question = st.chat_input("שאלי על מלאי או הזמנות...") or clicked
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.spinner("הסוכן עובד..."):
            r = run_agent(question, st.session_state.history, model_name)
        if r["error"]:
            st.session_state.chat.append({"role": "assistant", "content": "⚠️ " + r["error"]})
        else:
            st.session_state.history = r["messages"]
            table = None
            for s in r["steps"]:  # show lists as a table, not only as text
                if s["tool"] == "inventory_policy" and "items_to_order" in s["result"]:
                    table = pd.DataFrame(s["result"]["items_to_order"])[
                        ["sku", "name", "on_hand", "on_order", "reorder_point", "recommended_qty", "reliable"]]
            st.session_state.chat.append({"role": "assistant", "content": r["answer"],
                                          "steps": r["steps"], "table": table})
            st.session_state.pending = [s["args"] for s in r["steps"]
                                        if s["tool"] in tools.WRITE_TOOLS and "error" not in s["result"]]
        st.rerun()

    if st.session_state.pending:  # confirmation before any write action
        st.info(f"הסוכן מציע ליצור {len(st.session_state.pending)} טיוטות הזמנה:")
        st.dataframe(pd.DataFrame(st.session_state.pending), width="stretch")
        c1, c2 = st.columns(2)
        if c1.button("אשר"):
            for args in st.session_state.pending:
                tools.draft_purchase_request(**args)
            st.session_state.chat.append({"role": "assistant", "content": "טיוטות ההזמנה נוצרו."})
            st.session_state.pending = []
            st.rerun()
        if c2.button("בטל"):
            st.session_state.pending = []
            st.rerun()

# ---------- tab 3: saved draft purchase requests ----------
with tab_requests:
    if tools.REQUESTS_FILE.exists():
        st.dataframe(pd.read_csv(tools.REQUESTS_FILE), width="stretch")
    else:
        st.write("עדיין לא נוצרו טיוטות הזמנה.")

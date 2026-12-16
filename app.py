"""Streamlit app.  Owner: role B.   Run:  streamlit run app.py

TODO (role B) - the 8 requirements from the guidelines (section 6):
  1. Question field and conversation; a "שיחה חדשה" button resets it.
  2. 3-5 sample-question buttons.
  3. The agent's steps visible: an expander per tool call (name, arguments, result).
  4. Results as a table or chart, not only text.
  5. Approval before action: draft_purchase_request runs only after clicking "אשר".
  6. Model selection in the sidebar, from agent.config.MODELS.
  7. Spinner while the agent works; a clear message on 429 or tool failure; no traceback.
  8. One consistent language: Hebrew, right to left.

And what project 6 asks for:
  - "להזמנה היום" table: SKU, stock, ROP, recommended qty, reason, a checkbox per row.
  - Selecting an item shows a chart of stock vs ROP and of historical demand.
  - Service level choice (90% / 95% / 99%) that recomputes everything.
  - "צור טיוטות הזמנה" button for the checked rows.
  - A note that the free tier sleeps and the first load can take tens of seconds.
"""
import streamlit as st

st.set_page_config(page_title="סוכן הזמנות מלאי", layout="wide")
st.markdown("<style>body, .stApp {direction: rtl; text-align: right;}</style>", unsafe_allow_html=True)
st.title("סוכן הזמנות מלאי")
st.info("האפליקציה בבנייה.")

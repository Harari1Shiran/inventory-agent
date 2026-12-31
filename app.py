"""Streamlit app.  Owner: role B.   Run:  streamlit run app.py

Two tabs:
  "להזמנה היום"  - the order table straight from inventory_policy (no model, no API requests),
                   checkboxes, "צור טיוטות הזמנה" -> "אשר", and charts for the selected item.
  "שאלו את הסוכן" - chat with the agent: sample questions, the agent's steps, tables,
                   and "אשר" before any draft purchase request is written.
"""
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agent.agent import execute_pending, run_agent
from agent.config import MODELS
from tools import get_stock, inventory_policy
from tools.inventory import DEFAULT_DAYS, data_dir

# Pastel palette (theme colors are in .streamlit/config.toml)
LAVENDER, LAVENDER_LIGHT, LAVENDER_PALE, LAVENDER_DARK = "#7F77DD", "#AFA9EC", "#CECBF6", "#3C3489"
PEACH, MINT, TEXT = "#F0997B", "#5DCAA5", "#2E2A4A"
ORDERS_TABLE_WIDTH = 982  # px: the sum of the column widths in the order table, plus its border
TONES = {  # background, text, label
    "lavender": ("#EEEDFE", "#3C3489", "#534AB7"),
    "peach": ("#FAECE7", "#712B13", "#993C1D"),
    "butter": ("#FAEEDA", "#633806", "#854F0B"),
    "mint": ("#E1F5EE", "#085041", "#0F6E56"),
}

st.set_page_config(page_title="סוכן הזמנות מלאי", page_icon="📦", layout="wide")
st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Rubik:wght@400;500;600&display=swap" rel="stylesheet">
<style>
html, body, .stApp, .stApp * {{ font-family: 'Rubik', sans-serif; }}
.stApp [data-testid="stIconMaterial"], .stApp .material-symbols-rounded {{ font-family: 'Material Symbols Rounded'; }}
.stApp, [data-testid="stSidebar"], [data-testid="stChatMessage"], .stMarkdown, .stAlert,
[data-testid="stExpander"], .stTabs, .stRadio, .stSelectbox, .stCheckbox {{ direction: rtl; text-align: right; }}
[data-testid="stChatMessage"] {{ padding: 16px !important; background: #FFFFFF; border: 1px solid #E8E4F8; border-radius: 16px; }}  /* avatar on the right, same padding on both sides */
code, pre {{ direction: ltr; text-align: left; }}
[data-testid="stDataFrame"], [data-testid="stDataFrameResizable"] {{ direction: ltr; }}  /* the grid is always drawn left to right; RTL comes from the column order */
[data-testid="stChatMessageAvatarUser"] {{ background: #F4C0D1 !important; color: #72243E !important; }}
[data-testid="stChatMessageAvatarAssistant"] {{ background: {LAVENDER_PALE} !important; color: {LAVENDER_DARK} !important; }}
[data-testid="stSidebar"] {{ border-left: 1px solid {LAVENDER_PALE}; }}
[data-testid="stSidebar"][data-collapsed="true"], [data-testid="stSidebar"][data-collapsed="true"] * {{ visibility: hidden !important; }}  /* on a phone the closed sidebar stayed on screen as a narrow strip */
/* The order table keeps its full width, and its frame scrolls instead. An RTL frame opens at its right edge, so "בחירה" is always in view. */
.st-key-orders_table {{ direction: rtl; overflow-x: auto; overflow-y: hidden; padding-top: 44px; margin-top: -44px; }}  /* 44px: room for the toolbar above the table */
.st-key-orders_table > [data-testid="stElementContainer"] {{ min-width: {ORDERS_TABLE_WIDTH}px; }}
/* The small tables work the same way (rtl_table below). */
[class*="st-key-rtl_"] {{ direction: rtl; overflow-x: auto; overflow-y: hidden; }}
[class*="st-key-rtl_"] > [data-testid="stElementContainer"] {{ min-width: 560px; }}
[data-testid="stChatMessage"] li, [data-testid="stChatMessage"] p {{ direction: rtl; text-align: right; unicode-bidi: isolate; }}  /* a line that starts with "SKU-008" jumped to the left */
[data-testid="stChatMessage"] table {{ display: block; max-width: 100%; overflow-x: auto; }}  /* on a phone the last columns were cut off */
[data-testid="stChatMessage"] table :is(th, td) {{ white-space: nowrap; }}
[data-testid="stVerticalBlockBorderWrapper"], .st-key-frame {{ border-color: {LAVENDER_PALE} !important; border-radius: 18px !important; background: #FFFFFF; }}
h1, h2, h3 {{ color: {LAVENDER_DARK}; font-weight: 500 !important; }}
[data-testid="stHeading"], [data-testid="stHeading"] * {{ direction: rtl; text-align: right !important; }}
.stButton button {{ border-radius: 999px; height: auto; min-height: 2.5rem; }}
.stButton button p {{ white-space: normal; overflow: visible; text-overflow: clip; }}
.banner {{ background: linear-gradient(120deg, #EEEDFE 0%, #F6EFFA 55%, #FBEAF0 100%); border-radius: 22px;
          padding: 26px 30px; margin-bottom: 18px; display: flex; align-items: center; gap: 22px; }}
.banner .icon {{ font-size: 46px; background: #FFFFFFAA; border-radius: 18px; width: 76px; height: 76px;
                display: flex; align-items: center; justify-content: center; }}
.banner .hello {{ font-size: 15px; color: #534AB7; }}
.banner .title {{ font-size: 30px; font-weight: 600; color: {LAVENDER_DARK}; line-height: 1.25; }}
.banner .sub {{ font-size: 15px; color: #534AB7; margin-top: 4px; }}
.metric {{ border-radius: 16px; padding: 14px 18px; }}
.metric .label {{ font-size: 14px; }}
.metric .value {{ font-size: 32px; font-weight: 600; line-height: 1.2; }}
.metric .hint {{ font-size: 12px; opacity: .85; }}
</style>
""", unsafe_allow_html=True)


def metric_card(col, label: str, value, tone: str, hint: str = ""):
    bg, fg, lab = TONES[tone]
    col.markdown(f'<div class="metric" style="background:{bg};color:{fg}"><div class="label" style="color:{lab}">'
                 f'{label}</div><div class="value">{value}</div>'
                 f'<div class="hint" style="color:{lab}">{hint}</div></div>', unsafe_allow_html=True)


def greeting() -> str:
    hour = datetime.now(ZoneInfo("Asia/Jerusalem")).hour
    if 5 <= hour < 12:
        return "בוקר טוב"
    if 12 <= hour < 17:
        return "צהריים טובים"
    # "ערב טוב" until morning: "לילה טוב" is said when leaving, not as a greeting
    return "ערב טוב"


def style_chart(fig, title: str):
    fig.update_layout(title=dict(text=title, font=dict(size=17, color=LAVENDER_DARK)), height=360,
                      margin=dict(t=56, b=20, l=20, r=20), font=dict(family="Rubik", color=TEXT),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=-0.12))
    fig.update_xaxes(gridcolor="#EFECF8", zeroline=False)
    fig.update_yaxes(gridcolor="#EFECF8", zeroline=False)
    return fig

SERVICE_LEVELS = {"90%": 0.90, "95%": 0.95, "99%": 0.99}
HOLDING_QUESTION = "כמה עולה לנו להחזיק את המלאי בשנה?"
TOOL_LABELS = {
    "get_stock": "בדיקת מלאי",
    "get_demand_stats": "סטטיסטיקת ביקוש",
    "inventory_policy": "חישוב מדיניות מלאי",
    "draft_purchase_request": "טיוטת הזמנת רכש",
}


# ---------- state ----------

def reset_chat():
    st.session_state.chat = []        # what the screen shows: {"role", "content", "steps"}
    st.session_state.history = []     # what the agent gets: {"role", "content"}
    st.session_state.pending = None   # draft waiting for "אשר" (from the chat)
    st.session_state.requests = 0


if "chat" not in st.session_state:
    reset_chat()
if "table_pending" not in st.session_state:
    st.session_state.table_pending = None  # drafts waiting for "אשר" (from the order table)
    st.session_state.table_results = []    # what the last "אשר" in the order table returned
    st.session_state.table_round = 0       # goes up after "אשר", which clears the checkboxes


# ---------- data for the charts (display only; every number in the table comes from the tools) ----------

@st.cache_data
def load_demand() -> pd.DataFrame:
    df = pd.read_csv(data_dir() / "demand.csv", parse_dates=["date"])
    return df.groupby(["sku", "date"], as_index=False)["qty"].sum()


def demand_series(sku: str) -> pd.DataFrame:
    """Daily demand for one item, with 0 on days without a row (as in the tools)."""
    df = load_demand()
    end = df["date"].max()
    days = pd.date_range(end - timedelta(days=179), end, freq="D")
    s = df[df["sku"] == sku].set_index("date")["qty"].reindex(days, fill_value=0)
    first_sale = df.loc[df["sku"] == sku, "date"].min()
    if pd.notna(first_sale):
        s = s[s.index >= first_sale]
    return s.rename_axis("date").reset_index()


def suggested_questions(policy: dict, chat: list[dict], pending, limit: int = 5) -> list[str]:
    """Sample questions built from today's stock, so the buttons point at what needs attention now.

    The most urgent items come first (lowest stock compared to the reorder point), then items with
    a warning. After a question about one item, the follow-ups for that item come first.
    """
    to_order = sorted(policy["items_to_order"], key=lambda p: p["inventory_position"] / max(p["reorder_point"], 1))
    by_sku = {p["sku"]: p for p in to_order}
    names = {i["sku"]: i["name"] for i in get_stock()["items"]}
    asked = {m["content"] for m in chat if m["role"] == "user"}
    out: list[str] = []

    # follow-ups for the last item the user asked about
    last_user = next((m["content"] for m in reversed(chat) if m["role"] == "user"), "")
    mentioned = re.findall(r"SKU-\d{3}", last_user)
    if mentioned and mentioned[-1] in names:
        sku = mentioned[-1]
        if sku in by_sku and not pending:
            out.append(f"צור טיוטת הזמנה ל-{sku}")
        out.append(f"מה זמן האספקה של {names[sku]} ({sku})?")
        out.append(f"מה היה הביקוש של {sku} בחודשים האחרונים?")

    if to_order:
        out.append("מה צריך להזמין היום?")
        top = to_order[0]
        out.append(f"למה צריך להזמין את {top['name']} ({top['sku']})?")
        out.append(f"צור טיוטת הזמנה ל-{top['sku']}")
        if len(to_order) > 1:
            out.append(f"מה נקודת ההזמנה של {to_order[1]['sku']}?")
    else:
        out.append("האם יש היום פריט שקרוב לנקודת ההזמנה?")
    for f in policy["flagged"][:1]:
        out.append(f"למה {f['name']} ({f['sku']}) מסומן לבדיקה?")
    out.append(HOLDING_QUESTION)

    unique = [q for q in dict.fromkeys(out) if q not in asked]  # no repeats, nothing already asked
    return unique[:limit]


def readable_reason(text) -> str:
    """Shows a draft reason without "≤": in right-to-left text the browser mirrors it to "≥".
    The agent writes reasons like the example in its prompt (rule 6), which the official evaluation
    ran on, so the prompt stays as it is and only the display changes."""
    if not isinstance(text, str):
        return text
    text = re.sub(r"מצב מלאי (\d+(?:\.\d+)?) ≤ נקודת הזמנה (\d+(?:\.\d+)?)",
                  r"מצב המלאי = \1, נקודת הזמנה = \2", text)
    # same wording as reason_text, so a draft reads the same in the chat and in the table
    text = re.sub(r"זמן אספקה (\d+) ימים", r"אספקה תוך \1 ימים", text)
    return re.sub(r"\s*≤\s*", " קטן או שווה ל-", text)


def drafts_by_sku() -> dict[str, list[dict]]:
    """The saved drafts of each item, e.g. {"SKU-008": [{"request_id": "PR-0008", "qty": "154"}]}.
    A draft is not sent to the supplier, so it does not count as "בדרך" and the tools still say to
    order the item (the evaluation and the report work that way). The order table leaves these items
    out and lists the drafts under it, so no one makes a second draft."""
    path = data_dir() / "purchase_requests.csv"
    if not path.exists():
        return {}
    out: dict[str, list[dict]] = {}
    for r in pd.read_csv(path, dtype=str).to_dict("records"):
        if r.get("status", "draft") == "draft":
            out.setdefault(r["sku"], []).append(r)
    return out


# Wording errors the models repeat (check of all answers, 30.12): Qwen wrote "המצב המלאי (296) נמוך..."
# 8 times in the evaluation and "ולכן מגיע הזמנה" twice; GPT-OSS writes "המצב מלאי".
WORDING_FIXES = [
    # a prefix ו, ש or כש stays: "מכיוון שהמצב מלאי" -> "מכיוון שמצב המלאי"
    (re.compile(r"(?<![\u0590-\u05FF])(ו?כ?ש?)(?:המצב המלאי|המצב מלאי)(?![\u0590-\u05FF])"), r"\1מצב המלאי"),
    (re.compile(r"(?<![\u0590-\u05FF])(ו?)מגיע הזמנה(?=\s*(?:[.,;!:)]|$))", re.MULTILINE),
     r"\1הגיע הזמן להזמין"),  # only at the end of a clause: "האם מגיע הזמנה מהספק?" is left alone
]


def readable_answer(text: str) -> str:
    """Shows the agent's answer without a mirrored "≤" or "≥" (seen in the live app on 30.12, "19 ≤ 40"
    in the table of items to order). Between two numbers the comparison stays and is shown left to right
    (Unicode isolate); anywhere else it is written in words, as in readable_reason. Also fixes the
    WORDING_FIXES above. Display only: the history and the prompt stay as they are, so the evaluation
    results still hold."""
    for pattern, repl in WORDING_FIXES:
        text = pattern.sub(repl, text)
    def words(part: str) -> str:
        part = re.sub(r"\s*≤\s*", " קטן או שווה ל-", part)
        return re.sub(r"\s*≥\s*", " גדול או שווה ל-", part)
    out, last = [], 0
    for m in re.finditer(r"(\d+(?:[.,]\d+)*)\s*([≤≥])\s*(\d+(?:[.,]\d+)*)", text):
        out += [words(text[last:m.start()]), f"\u2066{m[1]} {m[2]} {m[3]}\u2069"]
        last = m.end()
    return "".join(out) + words(text[last:])


def reason_text(p: dict) -> str:
    # words and "=", no "≤": in right-to-left text the browser mirrors it and it reads as "≥"
    return (f"מצב המלאי = {p['inventory_position']}, נקודת הזמנה = {p['reorder_point']}, "
            f"אספקה תוך {p['lead_time_days']} ימים")


def rtl_table(df: pd.DataFrame, key: str):
    """A small read-only table whose first column is on the right.
    The grid is drawn left to right, so the columns go in reverse, as in the order table."""
    with st.container(key=f"rtl_{key}"):
        st.dataframe(df, hide_index=True, width="stretch", column_order=list(reversed(df.columns)))


def drafts_table(rows: pd.DataFrame, key: str):
    """Draft requests with Hebrew headers, always in the same order (the model may send the fields in any order)."""
    df = rows.copy()
    if "reason" in df:
        df["reason"] = df["reason"].map(readable_reason)
    if "created_at" in df:
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce").dt.strftime("%d.%m.%Y")
    if "status" in df:
        df["status"] = df["status"].replace({"draft": "טיוטה"})
    names = {"request_id": "מס' טיוטה", "created_at": "תאריך", "sku": "מק\"ט", "qty": "כמות",
             "reason": "נימוק", "status": "מצב"}
    rtl_table(df[[c for c in names if c in df]].rename(columns=names), key)


def requests_text(n: int) -> str:
    return "בקשה אחת למודל" if n == 1 else f"{n} בקשות למודל"


# ---------- sidebar ----------

with st.sidebar:
    st.subheader("ההגדרות שלך")
    if not MODELS:
        st.error("לא הוגדרו מודלים. מוסיפים אותם ב-agent/config.py.")
        st.stop()
    labels = [m["label"] for m in MODELS]
    model = MODELS[labels.index(st.selectbox("מודל שעונה בצ'אט", labels))]
    level_label = st.radio("רמת שירות", list(SERVICE_LEVELS), index=1, horizontal=True,
                           help="הסיכוי שהמלאי לא ייגמר בזמן שמחכים לספק. "
                                "רמה גבוהה יותר = יותר מלאי ביטחון ונקודת הזמנה גבוהה יותר.")
    service_level = SERVICE_LEVELS[level_label]
    # shown, not only in the "?" tooltip: reviewers missed it there (review on PR #3)
    st.caption(f"ברמת שירות {level_label}, המלאי מספיק עד שההזמנה מגיעה ב-{level_label} מהמקרים. "
               "רמה גבוהה יותר = יותר מלאי ביטחון.")
    if st.button("שיחה חדשה", width="stretch"):
        reset_chat()
        st.rerun()
    requests_box = st.empty()  # filled at the end, after this run's requests
    st.divider()
    st.caption("הנתונים סינתטיים, ו\"היום\" בהם הוא 15.12.2026.")
    st.caption("בדמו החי השרת החינמי נרדם כשאין בו שימוש, אז הטעינה הראשונה יכולה לקחת כמה עשרות שניות.")


policy = inventory_policy(service_level=service_level)
to_order = policy["items_to_order"]
summary = (f"היום יש {len(to_order)} פריטים שכדאי להזמין." if to_order
           else "המלאי מסודר, ואין היום פריטים שצריך להזמין.")
st.markdown(f"""
<div class="banner"><div class="icon">📦</div><div>
  <div class="hello">{greeting()}, ברוכים הבאים למחסן</div>
  <div class="title">סוכן הזמנות מלאי</div>
  <div class="sub">{summary} כל מספר מחושב בכלים, והסוכן מסביר אותו במילים.</div>
</div></div>""", unsafe_allow_html=True)

tab_orders, tab_chat = st.tabs(["📋 להזמנה היום", "💬 שאלו את הסוכן"])


# ---------- tab 1: order table ----------

with tab_orders:
    c1, c2, c3 = st.columns(3)
    metric_card(c1, "פריטים שנבדקו", policy["checked"], "lavender", "כל הפריטים במחסן")
    metric_card(c2, "להזמנה היום", len(to_order), "peach", f"ברמת שירות {level_label}")
    metric_card(c3, "שווה לבדוק", len(policy["flagged"]), "butter", "פריטים עם אזהרה")
    st.write("")

    with st.container(border=True):
        st.subheader("מה כדאי להזמין היום")
        drafts = drafts_by_sku()
        open_items = [p for p in to_order if p["sku"] not in drafts]
        if not to_order:
            st.success("אין היום פריטים שצריך להזמין. בכל הפריטים המלאי מעל נקודת ההזמנה.")
        elif not open_items:
            st.info("לכל הפריטים שצריך להזמין היום כבר יש טיוטה. הם מופיעים למטה.")
        else:
            st.caption("מסמנים את הפריטים שרוצים להזמין ולוחצים על \"הכנת טיוטות הזמנה\". "
                       "שום דבר לא נכתב לפני אישור.")
            table = pd.DataFrame([{
                "בחירה": False,
                "מק\"ט": p["sku"],
                "שם": p["name"],
                "מלאי במחסן": p["on_hand"],
                "בדרך": p["on_order"],
                "נקודת הזמנה": p["reorder_point"],
                "כמות מומלצת": p["order_qty"],
                "למה": reason_text(p) + ("" if p["reliable"] else " ⚠️ " + p["warning"]),
            } for p in open_items])
            # The grid is drawn left to right, so the columns go in reverse to read right to left:
            # "בחירה" on the right edge, "למה" on the left. If the widths below change, update
            # ORDERS_TABLE_WIDTH: it keeps the right edge (where reading starts) in view.
            orders_frame = st.container(key="orders_table")  # scrolls sideways on a narrow screen (CSS above)
            edited = orders_frame.data_editor(
                table, hide_index=True, width="stretch", key=f"orders_{service_level}_{st.session_state.table_round}",
                column_order=list(reversed(table.columns)),
                disabled=[c for c in table.columns if c != "בחירה"],
                column_config={
                    "בחירה": st.column_config.CheckboxColumn("בחירה", help="מסמנים כדי להכין טיוטת הזמנה", width=70),
                    "מק\"ט": st.column_config.TextColumn(width=90),
                    "שם": st.column_config.TextColumn(width=140),
                    "מלאי במחסן": st.column_config.NumberColumn(width=90),
                    "בדרך": st.column_config.NumberColumn(width=60),
                    "נקודת הזמנה": st.column_config.NumberColumn(width=100),
                    "כמות מומלצת": st.column_config.NumberColumn(width=100),
                    "למה": st.column_config.TextColumn(width=330, help="מעבירים את העכבר מעל התא כדי לראות את כל הנימוק"),
                },
            )
            chosen = edited[edited["בחירה"]]
            if st.button(f"הכנת טיוטות הזמנה ({len(chosen)})", disabled=chosen.empty):
                by_sku = {p["sku"]: p for p in to_order}
                st.session_state.table_results = []
                st.session_state.table_pending = {"tool": "draft_purchase_request", "calls": [
                    {"sku": s, "qty": by_sku[s]["order_qty"],
                     "reason": f"{reason_text(by_sku[s])}, רמת שירות {level_label}"}
                    for s in chosen["מק\"ט"]]}

        pending = st.session_state.table_pending
        if pending:
            st.markdown("**רגע לפני שנכתבות הטיוטות:** הן נשמרות בקובץ מקומי בלבד, ולא נשלחות לספק.")
            drafts_table(pd.DataFrame(pending["calls"]), "table_pending")
            a, b, _ = st.columns([1, 1, 4])
            if a.button("✓ אשר", key="approve_table", type="primary", width="stretch"):
                # rerun, so "אשר" and "ביטול" don't stay on screen after the drafts were already saved
                st.session_state.table_results = execute_pending(pending)
                st.session_state.table_pending = None
                st.session_state.table_round += 1
                st.rerun()
            if b.button("ביטול", key="cancel_table", width="stretch"):
                st.session_state.table_pending = None
                st.rerun()

        saved = [r["request_id"] for r in st.session_state.table_results if r.get("ok")]
        if saved:
            st.success("הטיוטות נשמרו: " + ", ".join(saved))
        for r in st.session_state.table_results:
            if "error" in r:
                st.error(r["error"])

        # every saved draft, also of items that are not in the list (the table at the end of the tab is gone)
        saved_drafts = [d for rows in drafts.values() for d in rows]
        if saved_drafts:
            one = len(saved_drafts) == 1
            st.markdown("**טיוטת הזמנה שנשמרה**" if one else f"**טיוטות הזמנה שנשמרו ({len(saved_drafts)})**")
            st.caption("פריט שיש לו טיוטה לא מופיע ברשימה למעלה. הטיוטה עוד לא נשלחה לספק, "
                       "ולכן המלאי שלו לא משתנה עד שההזמנה יוצאת.")
            stock = {i["sku"]: i for i in get_stock()["items"]}
            rtl_table(pd.DataFrame([{
                "מס' טיוטה": d["request_id"],
                "תאריך": pd.to_datetime(d.get("created_at"), errors="coerce").strftime("%d.%m.%Y"),
                "מק\"ט": d["sku"],
                "שם": stock.get(d["sku"], {}).get("name", ""),
                "כמות": int(float(d["qty"])),
                "מלאי במחסן": stock.get(d["sku"], {}).get("on_hand", ""),
            } for d in sorted(saved_drafts, key=lambda d: d["request_id"])]), "saved_drafts")

        if policy["flagged"]:
            with st.expander(f"⚠️ פריטים ששווה לבדוק ({len(policy['flagged'])})"):
                rtl_table(pd.DataFrame(policy["flagged"]).rename(
                    columns={"sku": "מק\"ט", "name": "שם", "warning": "למה"}), "flagged")

    st.write("")
    with st.container(border=True):
        st.subheader("מבט על פריט אחד")
        stock_rows = get_stock()["items"]
        options = [f"{r['sku']} · {r['name']}" for r in stock_rows]
        default = next((i for i, r in enumerate(stock_rows) if to_order and r["sku"] == to_order[0]["sku"]), 0)
        sku = stock_rows[options.index(st.selectbox("בחרו פריט", options, index=default))]["sku"]
        p = inventory_policy(sku=sku, service_level=service_level)

        m1, m2, m3, m4 = st.columns(4)
        stock_hint = (f"{p['on_hand']} במחסן + {p['on_order']} בדרך" if p["on_order"] > 0
                      else f"{p['on_hand']} במחסן")
        metric_card(m1, "מצב מלאי", p["inventory_position"], "lavender", stock_hint)
        metric_card(m2, "נקודת הזמנה", p["reorder_point"], "peach", "מתחתיה מזמינים")
        metric_card(m3, "מלאי ביטחון", p["safety_stock"], "mint", "עתודה לביקוש גבוה מהצפוי")
        metric_card(m4, "כמות להזמנה", p["order_qty"], "lavender",
                    "כדאי להזמין עכשיו" if p["should_order"] else "אין צורך כרגע")
        if p["warning"]:
            st.warning(p["warning"])

        g1, g2 = st.columns(2)
        with g1:
            fig = go.Figure()
            # the total is what is compared with the reorder point: without it, in-stock and on-order
            # can each sit below the line while together they are above it (review on PR #32)
            fig.add_bar(x=["במחסן", "בדרך", "סה\"כ"], y=[p["on_hand"], p["on_order"], p["inventory_position"]],
                        marker_color=[LAVENDER_LIGHT, LAVENDER_PALE, LAVENDER], width=0.5,
                        text=[p["on_hand"], p["on_order"], p["inventory_position"]],
                        textposition="outside", cliponaxis=False,
                        textfont=dict(size=15, color=LAVENDER_DARK), showlegend=False)
            # a light background keeps the labels readable where they cross the dark "סה"כ" bar (review on PR #32)
            # a new dict for each line: plotly writes the label's position into the dict it gets
            fig.add_hline(y=p["reorder_point"], line_dash="dash", line_color=PEACH, line_width=2,
                          annotation_text=f"נקודת הזמנה {p['reorder_point']}",
                          annotation=dict(bgcolor="rgba(255,255,255,0.85)", borderpad=2))
            fig.add_hline(y=p["safety_stock"], line_dash="dot", line_color=MINT, line_width=2,
                          annotation_text=f"מלאי ביטחון {p['safety_stock']}", annotation_position="bottom right",
                          annotation=dict(bgcolor="rgba(255,255,255,0.85)", borderpad=2))
            st.plotly_chart(style_chart(fig, "מלאי מול נקודת ההזמנה"), width="stretch")
        with g2:
            series = demand_series(sku)
            fig = go.Figure()
            if not series["qty"].any():  # no sales at all: the series is all zeros, not empty
                fig.add_annotation(text="לפריט הזה אין ביקוש בנתונים", showarrow=False, font=dict(size=16))
                fig.update_xaxes(visible=False)
                fig.update_yaxes(visible=False)
            else:
                fig.add_scatter(x=series["date"], y=series["qty"], mode="lines", name="ביקוש יומי",
                                line=dict(color=LAVENDER, width=1.6), fill="tozeroy", fillcolor="rgba(206,203,246,0.35)")
                end = series["date"].max()
                # a short history (SKU-039) starts at the first sale: the mean is computed from those days only
                start = max(end - timedelta(days=DEFAULT_DAYS - 1), series["date"].min())
                n_days = (end - start).days + 1
                fig.add_vrect(x0=start, x1=end, fillcolor=LAVENDER_PALE,
                              opacity=0.25, line_width=0, annotation_text=f"\u202b{n_days} הימים שבחישוב\u202c")  # RTL marks: the text starts with a number
                if p["mean_daily"]:
                    # only across the shaded days: the mean is computed from them, not from the whole chart
                    fig.add_shape(type="line", x0=start, x1=end, y0=p["mean_daily"], y1=p["mean_daily"],
                                  line=dict(color=PEACH, width=2, dash="dash"))
                    fig.add_annotation(x=start, y=p["mean_daily"], text=f"ממוצע {p['mean_daily']:.1f} ביום",
                                       showarrow=False, xanchor="left", yanchor="bottom", font=dict(color=TEXT),
                                       bgcolor="rgba(255,255,255,0.85)", borderpad=2)
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_chart(fig, "ביקוש יומי לאורך זמן"), width="stretch")



# ---------- tab 2: chat ----------

def show_steps(steps: list[dict], key: str):
    for i, s in enumerate(steps):
        with st.expander(f"הסוכן השתמש ב: {TOOL_LABELS.get(s['tool'], s['tool'])}"):
            st.markdown("**מה הסוכן ביקש**")
            st.json(s["arguments"] or {}, expanded=True)
            st.markdown("**מה חזר מהכלי**")
            result = s["result"]
            rows = result.get("items_to_order") if isinstance(result, dict) else None
            if rows:
                rtl_table(pd.DataFrame(rows)[["sku", "name", "inventory_position", "reorder_point",
                                                 "order_qty", "lead_time_days"]].rename(columns={
                    "sku": "מק\"ט", "name": "שם", "inventory_position": "מצב מלאי",
                    "reorder_point": "נקודת הזמנה", "order_qty": "כמות להזמנה", "lead_time_days": "זמן אספקה"}),
                    f"step_{key}_{i}")
            st.json(result, expanded=False)


def ask(question: str):
    st.session_state.chat.append({"role": "user", "content": question, "steps": []})
    with st.spinner("הסוכן בודק את הנתונים..."):
        r = run_agent(st.session_state.history, question, model["provider"], model["model"],
                      service_level=service_level)
    st.session_state.requests += r["requests"]
    st.session_state.history = r["history"]
    # a question asked before "אשר" does not drop the draft: it waits until "אשר", "ביטול" or a new draft
    st.session_state.pending = r["pending_action"] or st.session_state.pending
    st.session_state.chat.append({"role": "assistant", "content": r["answer"], "steps": r["steps"],
                                  "error": r["error"], "requests": r["requests"]})


with tab_chat:
    for n, msg in enumerate(st.session_state.chat):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                show_steps(msg["steps"], str(n))
                if msg.get("error"):
                    st.error(msg["content"])
                else:
                    st.markdown(readable_answer(msg["content"]))
                st.caption(requests_text(msg.get("requests", 0)))
            else:
                st.markdown(msg["content"])

    pending = st.session_state.pending
    if pending:
        with st.container(border=True):
            st.markdown("**הסוכן הכין טיוטת הזמנה.** היא תישמר בקובץ מקומי רק לאחר לחיצה על אישור.")
            drafts_table(pd.DataFrame(pending["calls"]), "chat_pending")
            a, b, _ = st.columns([1, 1, 4])
            if a.button("✓ אשר", key="approve_chat", type="primary", width="stretch"):
                results = execute_pending(pending)
                st.session_state.pending = None
                lines = [f"הטיוטה מוכנה ({r['request_id']}): {r['sku']}, {r['qty']} יחידות" if r.get("ok")
                         else f"שגיאה: {r['error']}" for r in results]
                note = "\n".join(lines)
                st.session_state.chat.append({"role": "assistant", "content": note, "steps": [], "requests": 0})
                st.session_state.history.append({"role": "assistant", "content": note})
                st.rerun()
            if b.button("ביטול", key="cancel_chat", width="stretch"):
                st.session_state.pending = None
                st.session_state.chat.append({"role": "assistant", "content": "בסדר, ביטלתי. לא נוצרה טיוטה.",
                                              "steps": [], "requests": 0})
                st.session_state.history.append({"role": "assistant", "content": "הטיוטה בוטלה."})
                st.rerun()

    # Sample questions sit right above the input box, so they stay in reach as the chat grows
    st.markdown("**אפשר לבחור אחת מהשאלות האלה, או לכתוב שאלה משלך למטה**" if not st.session_state.chat
                else "**שאלות נוספות שאפשר לשאול**")
    clicked = None
    samples = suggested_questions(policy, st.session_state.chat, st.session_state.pending)
    for start in range(0, len(samples), 3):
        row = samples[start:start + 3]
        for col, q in zip(st.columns(3), row):
            # non-breaking hyphen on screen only, so "SKU-008" never splits across two lines
            if col.button(q.replace("-", "\u2011"), key=f"sample_{q}", width="stretch"):
                clicked = q
    if clicked:
        ask(clicked)
        st.rerun()

    question = st.chat_input("מה תרצו לדעת על המלאי?")
    if question:
        ask(question)
        st.rerun()

requests_box.caption(f"בשיחה הזו: {requests_text(st.session_state.requests)}")

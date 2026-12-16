# inventory-agent

סוכן מבוסס מודל שפה שעוזר למנהל/ת מחסן להחליט **מה להזמין היום ובאיזו כמות**. הסוכן מחשב לכל פריט מלאי ביטחון (SS), נקודת הזמנה (ROP) וכמות הזמנה כלכלית (EOQ) דרך כלים, מנמק כל המלצה במספרים, ויוצר טיוטות הזמנה רק אחרי אישור.

פרויקט מסכם בקורס Vibe Coding (מודלי שפה), פרויקט 6: ניהול מלאי והזמנות חוזרות.

> הפרויקט בבנייה. הכלים והנתונים מוכנים; הסוכן, האפליקציה וההערכה בעבודה.

## התקנה
```bash
python -m venv .venv
.venv\Scripts\activate        # ב־Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env        # ב־Mac/Linux: cp .env.example .env
```
ואז ממלאים ב־`.env` את המפתחות שלכן.

## משתני סביבה
| משתנה | מה זה |
|---|---|
| `GROQ_API_KEY` | מפתח API של Groq |
| `OPENROUTER_API_KEY` | מפתח API של OpenRouter |
| `GEMINI_API_KEY` | מפתח API של Google AI Studio |

מספיק מפתח לספק אחד כדי להריץ. בדמו החי המפתחות נשמרים ב־Secrets של Streamlit Community Cloud.

## הרצה
```bash
python data/generate.py      # מייצר מחדש את הנתונים (seed קבוע, אותה תוצאה בכל פעם)
python -m pytest             # בדיקות לכלים
streamlit run app.py         # האפליקציה
python -m evaluation.run_eval  # הערכה על כל המודלים
```

## מבנה
| נתיב | מה יש בו |
|---|---|
| `data/` | מחולל הנתונים הסינתטיים וקבצי ה־CSV |
| `tools/` | ארבעת הכלים: `get_stock`, `get_demand_stats`, `inventory_policy`, `draft_purchase_request` |
| `agent/` | הגדרות ספק ומודל, ולולאת הסוכן |
| `app.py` | אפליקציית Streamlit |
| `evaluation/` | סט הבדיקה, כלל ההצלחה, התוצאות |
| `tests/` | בדיקות לכלים |
| `AGENTS.md` | הנחיות לכלי ה־AI (`CLAUDE.md` ו־`GEMINI.md` מפנים אליו) |

## הנתונים
סינתטיים, נוצרים ב־`data/generate.py`: 40 פריטים, 180 ימי ביקוש (עד 15.12.2026). הוכנסו בכוונה פריט עם קפיצה עונתית (`SKU-008`), פריט חדש עם 10 ימי היסטוריה (`SKU-039`), ופריט בלי ביקוש (`SKU-040`).

## הנוסחאות
`SS = z·σd·√L` · `ROP = d̄·L + SS` · `EOQ = √(2DS/H)`, כאשר `D = 365·d̄` ו־`H = unit_cost × holding_rate`. ההחלטות המדויקות (חלון, עיגול, ספים) כתובות ב־`AGENTS.md`.

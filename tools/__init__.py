"""Tool registry: the functions, their JSON schemas for the model, and a safe runner."""
import json

from .inventory import draft_purchase_request, get_demand_stats, get_stock, inventory_policy

TOOLS = {
    "get_stock": get_stock,
    "get_demand_stats": get_demand_stats,
    "inventory_policy": inventory_policy,
    "draft_purchase_request": draft_purchase_request,
}

# Tools that write something: the app runs them only after the user approves.
WRITE_TOOLS = {"draft_purchase_request"}

# OpenAI-compatible tool definitions (Groq, OpenRouter and Google AI Studio accept this format).
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_stock",
        "description": "מלאי במחסן ובהזמנה, ערך המלאי ועלות ההחזקה השנתית שלו. בלי sku מחזיר את כל הפריטים וסכומים כוללים.",
        "parameters": {"type": "object", "properties": {
            # null is allowed: some models send "sku": null for "every item", and Groq rejects the
            # whole request (400 tool_use_failed) when the schema says string only
            "sku": {"type": ["string", "null"], "description": "מק\"ט, למשל SKU-017. להשמיט כדי לקבל את כל הפריטים."},
        }},
    }},
    {"type": "function", "function": {
        "name": "get_demand_stats",
        "description": "ממוצע וסטיית תקן של הביקוש היומי, ומספר ימי ההיסטוריה. מסמן אם ההערכה לא אמינה.",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string", "description": "מק\"ט"},
            "days": {"type": "integer", "description": "כמה ימים אחורה, 1 עד 180. ברירת מחדל 90."},
        }, "required": ["sku"]},
    }},
    {"type": "function", "function": {
        "name": "inventory_policy",
        "description": "מחשב מלאי ביטחון (SS), נקודת הזמנה (ROP) וכמות הזמנה כלכלית (EOQ), ומחליט אם להזמין. בלי sku בודק את כל הפריטים ומחזיר רק את אלה שצריך להזמין, ואת הפריטים המסומנים.",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": ["string", "null"], "description": "מק\"ט. להשמיט כדי לבדוק את כל הפריטים."},
            "service_level": {"type": "number", "enum": [0.90, 0.95, 0.99], "description": "רמת שירות. ברירת מחדל 0.95."},
        }},
    }},
    {"type": "function", "function": {
        "name": "draft_purchase_request",
        "description": "יוצר טיוטת הזמנת רכש בקובץ מקומי. פעולה שכותבת: להפעיל רק אחרי שהמשתמש אישר במפורש.",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string", "description": "מק\"ט"},
            "qty": {"type": "integer", "description": "כמות ליחידות שלמות"},
            "reason": {"type": "string", "description": "נימוק קצר במספרים"},
        }, "required": ["sku", "qty", "reason"]},
    }},
]


def run_tool(name: str, arguments) -> dict:
    """Run a tool by name with arguments from the model (dict or JSON string). Never raises."""
    if name not in TOOLS:
        return {"error": f"כלי לא מוכר: {name}"}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return {"error": "הארגומנטים אינם JSON תקין"}
    if not isinstance(arguments, dict):
        return {"error": "הארגומנטים חייבים להיות אובייקט"}
    try:
        return TOOLS[name](**arguments)
    except TypeError as e:
        return {"error": f"ארגומנטים שגויים לכלי {name}: {e}"}
    except Exception as e:  # a tool must never crash the agent
        return {"error": f"הכלי {name} נכשל: {e}"}

# -*- coding: utf-8 -*-
"""practice/ch31_agent_with_tools.py — Chapter 31: an agent loop, no API.

Run:       python ch31_agent_with_tools.py
Needs:     only the standard library.

What you practice:
  1. The agent loop: think -> call a tool -> observe -> decide.
  2. The brakes the chapter treats as nonnegotiable: step limit, human
     approval threshold, and complete trace.
  3. Reading an agent trace with a critical eye.

The "brain" here is a rule-based (deterministic) planner so it runs without an
API. In a real agent, every "decide" is a call to the LLM.
"""

HUMAN_APPROVAL_THRESHOLD = 200.0   # USD: above this, ask permission
MAX_STEPS = 8                      # brake against infinite loops
ORDER_ID = "7741"                  # try "8130"

# ---------- Tools (mock): real inputs and outputs, no network ----------

ORDERS = {
    "7741": {"customer": "Lucy M.", "item": "Monstera deliciosa", "amount": 34.90,
             "status": "delivered", "issue": "arrived broken"},
    "8130": {"customer": "Andrew P.", "item": "XL planter", "amount": 240.00,
             "status": "delivered", "issue": "arrived broken"},
}
POLICY = ("Full refund if the item arrives damaged and the amount is "
          "$200 or less. Above that, human approval.")

def t_find_order(order_id):
    order = ORDERS.get(order_id)
    return order or {"error": "order not found"}

def t_read_policy(topic):
    return POLICY if topic == "refunds" else {"error": "no policy for that topic"}

def t_issue_refund(order_id, amount, human_approved=False):
    if amount > HUMAN_APPROVAL_THRESHOLD and not human_approved:
        return {"result": "BLOCKED", "reason": "needs human approval"}
    return {"result": "OK", "refunded": amount, "order": order_id}

TOOLS = {
    "find_order": t_find_order,
    "read_policy": t_read_policy,
    "issue_refund": t_issue_refund,
}

# ---------- The rule-based "brain" (in a real agent: LLM calls) ----------

def decide(step, memory):
    """Return (action, arguments). Fixed rules that mimic the chapter's LLM."""
    order = memory.get("order")
    if order is None:
        return "find_order", {"order_id": ORDER_ID}
    if memory.get("policy") is None:
        return "read_policy", {"topic": "refunds"}
    if memory.get("refund") is None:
        return "issue_refund", {"order_id": order["id"], "amount": order["amount"]}
    return "DONE", {}

def execute(action, args, memory):
    result = TOOLS[action](**args)
    if action == "find_order":
        if "error" not in result:
            result["id"] = args["order_id"]
            memory["order"] = result
    elif action == "read_policy":
        memory["policy"] = result
    else:
        memory["refund"] = result
    return result

def main():
    print("=" * 62)
    print("COMPLETE AGENT TRACE (task: 'my item arrived broken')")
    print("=" * 62)
    memory = {}
    for step in range(1, MAX_STEPS + 1):
        action, args = decide(step, memory)
        if action == "DONE":
            print(f"[step {step}] DONE — final reply to the customer")
            break
        print(f"[step {step}] CALL    {action}({args})")
        observation = execute(action, args, memory)
        print(f"[step {step}] OBSERVE {observation}")
    else:
        print("BRAKES: MAX_STEPS ran out. That's how you stop an AutoGPT loop.")

    print()
    print("Reading the trace (with a critical eye):")
    print("  1. The agent did NOT refund right away: it checked the rules first.")
    print("  2. The policy and the $200 threshold are the invisible 'brakes'.")
    print("  3. Set ORDER_ID = \"8130\" and run it again: the $240 refund comes back")
    print("     BLOCKED because no human approved it. That's agent design.")

if __name__ == "__main__":
    main()

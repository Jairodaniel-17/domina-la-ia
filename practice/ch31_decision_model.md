# Practice Project · Chapter 31 — Routing Without Generating Text (the Laya Decision Model)

Goes with the section "Decision Models: When You Don't Need to Generate Text."

## What you'll do

Download **Laya** (Convai Innovations, Apache 2.0) and use it as the first step of a support agent: route 10 messages to three queues (`billing`, `technical`, `shipping`), time each decision, and send the low-confidence cases to a person.

## Requirements

- Python 3.10 to 3.13. From the `practice/` folder, in your virtual environment (see [README.md](README.md)):
  `pip install -r requirements-ch31.txt`
- There is no PyTorch 2.11 for Intel Macs: this project doesn't run there.
- Disk: ~0.6 GB (multilingual checkpoint) or ~1.7 GB (English checkpoint, `--model root`).
- GPU optional. It works on CPU too, with latencies in the hundreds of milliseconds.
- If loading hangs and you have TensorFlow installed, set `USE_TF=0` before running.

## How to run it

```bash
cd practice
python ch31_decision_model.py                 # multilingual checkpoint (default)
python ch31_decision_model.py --model root    # English-only checkpoint, to compare
```

The script pins a specific revision of the model repository and imports its inference code (`rl_agent_api.py`, `rl_common.py`). Read those files first: running code from a repository means trusting its author.

## Verified result (Dec. 22, 2026, RTX 3050 6 GB, torch 2.11, transformers 4.57)

| Checkpoint | Hits (of 9 labeled) | Sent to a person (of 10) | Median latency |
|---|---|---|---|
| `multilingual` (mmBERT-base) | 9 | 2 | 23–48 ms |
| English root (ModernBERT-large) | 8 | 5 | 31–185 ms |

What it says: with these 10 messages, the multilingual checkpoint only hesitates on two: the greeting that fits no queue and the refund request, which it gets right but with a confidence of 0.15, so the threshold holds it back. The English checkpoint picks almost as well, but with such low confidence that half the messages end up with a person, and its one mistake (an app crash routed to shipping) comes with a confidence of 0.06. Your milliseconds will depend on your hardware: what matters is the order of magnitude compared with an LLM that writes.

On CPU (checked on December 24, 2026) both checkpoints get the same hits, with a median of about 60 ms for the multilingual one and 165 ms for the English one.

## Break it on purpose

1. Raise `CONFIDENCE_THRESHOLD` to 0.8. How many messages go to a person now? What threshold would you use, and why?
2. Add a fourth option to `criteria` ("other: greetings and general questions") and run it again. What happens to the last message?
3. Write an ambiguous message ("I was charged shipping for an order that never arrived") and predict, before you run it, the queue and the confidence.
4. Paste in an email longer than 400 words. The English checkpoint reads only 512 tokens: does the decision change if the key information is at the end?

## Heads-up

- The speed and cost figures published by TypeSafe AI (Jev) and Convai (Laya) are **vendor claims**. This practice project measures only Laya, on one machine with 10 messages: it isn't a benchmark.
- Laya's out-of-the-box confidence tends to run too high (its own model card says so); calibrate it with your data before you use the threshold in production.

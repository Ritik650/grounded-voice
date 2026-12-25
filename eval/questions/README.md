# Question sets

`technician.jsonl` holds 99 test questions and 28 development questions, all written by the
author of the assistant.

`held_out.jsonl` is a blank template for 30 questions written by someone else: 10 English, 10
Hindi, 10 Tamil. **Never tune on it.** Do not change a prompt, threshold, manual summary or rule
because of a result here. Once a question has been used that way, replace it.

Fill in one line per question:

| Field | What to write |
|---|---|
| `question` | What a technician would say. Blank lines are skipped. |
| `gold` | The section(s) holding the answer, e.g. `["daikin-ftk-b.md#E7"]`. Leave `[]` when the manuals do not cover it and the right reply is a refusal. Aim for about 8 of these. |
| `must_include` | Optional facts the answer has to state, e.g. `["outdoor fan"]`. |

The part after `#` is the code, or the heading when there is no code: `python -m
eval.held_out --sections` lists them all. Write the questions before looking at what the
assistant says to them.

    python -m eval.held_out                 # checks the file, then runs it once

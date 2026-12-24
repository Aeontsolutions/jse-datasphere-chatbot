# Postmortem: 504 Gateway Timeout on datasphere chat

| | |
|---|---|
| Status | Draft |
| Incident date | 2026-12-04 (Japan time); 2026-12-03 UTC |
| Author | Drafted with Claude Code |
| Owner | To be assigned |
| Severity | Medium (proposed) |

## Summary

A user of the datasphere chat saw a CloudFront "504 Gateway Timeout" page. Two attempts at the same question took 342s and 243s, almost all of it in the Gemini call that writes the answer. The chatbot set no time limit on that call. Both answers were lost, and both were logged as successful.

## Impact

- One user is known to be affected. We have not checked for others.
- Two answers never reached the datasphere.
- A reworded question in a new chat took 39s and was saved. The user carried on in that chat.

## Timeline

All times Japan Standard Time (UTC+9), 2026-12-04.

| Time | Event |
|---|---|
| 05:34:58 | Question about past delistings received |
| 05:36:46 | Same question sent again |
| about 05:37 | User sees the 504 page (reported time) |
| 05:36 to 05:38 | Chatbot load balancer records two 504s (120s limit) |
| 05:39:12 | Reworded question sent in a new chat |
| 05:39:51 | Reworded question answered (39s) |
| 05:40:41 | First request finishes after 342s, logged as success |
| 05:40:48 | Second request finishes after 243s, logged as success |
| 05:54:04 | A later request finishes after 72s; its one-word routing check took 70s |

## Detection

A user reported it. We know of no alert that fired.

## Root cause and contributing factors

Request path: browser, CloudFront, datasphere web app (Django), chatbot load balancer, chatbot `POST /chat/stream`.

**Confirmed**

- The writing call took 338s and 238s. Thinking and output token counts were normal.
- No timeout or retry is set on the Gemini client (`fastapi_app/app/gemini_client.py`).
- `/chat/stream` sends nothing until the whole answer is ready, and the datasphere app waits for it.
- The chatbot load balancer limit is 120s, shorter than both requests.
- Success is logged when the app produces a reply, whether or not the caller still receives it.

**Inferred**

- The delay was on Google's side. Other requests completed normally meanwhile, and a routing check also stalled later. We found no official incident report.
- CloudFront stopped waiting first, since the page shown was CloudFront's. Its configured timeout has not been read.
- The 05:36:46 attempt produced the reported page.

## What went well

- Logs and per-phase timings in BigQuery were enough to trace each request.

## What went badly

- Nothing alerted us.
- Success flags hid the failure.
- The datasphere's CloudFront and load balancer are in an AWS account the investigation could not read.
- Slow answers were already known: 18 of 45 uncached prod chat requests since 4 November took over 30s.

## Action items

The first three are in review in the pull request that adds this document; none is deployed. The rest are proposed.

| Action | Type | Owner | Due | Ticket | Status |
|---|---|---|---|---|---|
| Limit Gemini calls (10s routing, 75s answer), one retry | Prevent | TBD | TBD | | In review |
| Return a plain failure message in `response`; do not cache it | Mitigate | TBD | TBD | | In review |
| Log errors and caller disconnects as failures | Detect | TBD | TBD | | In review |
| Alert on slow or failed chat requests | Detect | TBD | TBD | | Proposed |
| Raise chatbot load balancer limit from 120s to 240s and record it in code | Mitigate | TBD | TBD | | Proposed |
| Check and raise CloudFront and datasphere load balancer timeouts | Mitigate | TBD | TBD | | Proposed |
| Stream the answer or show progress | Prevent | TBD | TBD | | Proposed |

## Related finding

When the answer-writing call raises an error, the chatbot returns the raw error text as the reply and logs a success; on a first question it can also be cached (found by reading the code, not seen in this incident).

## Open questions

- What is CloudFront's timeout?
- Why did Gemini stall?
- How many other users have seen this page?

## Evidence

- CloudWatch log group `/copilot/jse-datasphere-chatbot-prod-api`, 2026-12-03 20:30 to 21:00 UTC. Request IDs start `b95bea9b`, `23d3e37e`, `d9860937`.
- BigQuery `jse_raw_financial_data_dev_elroy.interactions`, column `phase_costs_json`.
- Metric `HTTPCode_ELB_504_Count` on the chatbot prod load balancer.

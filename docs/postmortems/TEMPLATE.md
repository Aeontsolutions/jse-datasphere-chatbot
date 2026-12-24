# Postmortem: <short title>

Copy this file to `YYYY-MM-DD-short-title.md`. Postmortems are blameless: describe how the system let the failure happen, not who is at fault. Do not name end users.

**When to write one:** a person saw an error or lost work, there was an outage or data problem, or a fault went unnoticed by monitoring. Draft it within 3 working days.

| | |
|---|---|
| Status | Draft / Reviewed / Closed |
| Incident date | |
| Author | |
| Owner | |
| Severity | High (outage or data loss) / Medium (feature failed for some) / Low |

## Summary

Three to five sentences: what happened, who was affected, why.

## Impact

What users saw, how many, for how long, and what was lost.

## Timeline

State one time zone and use it throughout.

| Time | Event |
|---|---|
| | |

## Detection

How we found out, and how long it took. Should an alert have caught it?

## Root cause and contributing factors

Mark each statement **Confirmed** (with evidence) or **Inferred**.

## What went well

## What went badly

## Action items

| Action | Type (prevent / detect / mitigate) | Owner | Due | Ticket | Status |
|---|---|---|---|---|---|
| | | | | | |

## Open questions

## Evidence

Log groups, queries, metrics and links, so someone else can check the findings. No secrets or personal data.

---

Close the postmortem only when every action item is done or explicitly declined. Review open ones monthly.

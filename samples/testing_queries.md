# Market Scout Testing Queries

Use these prompts in `POST /api/v1/market-scout` in Swagger (`/docs`) or in the chat UI. Results and posting counts can change as job sources update, so check the workflow and scope rather than expecting exact counts.

## 1. Clear request with natural-language details

> I’m exploring a move into data analytics around Bengaluru. Find mid-level Data Analyst roles involving SQL, Python, and dashboards. Remote or hybrid would work, and include salary details where employers share them.

**Check:** It should identify a Data Analyst search around Bengaluru, understand the experience and work-mode clues, and present a search plan for approval. If the model asks a follow-up, answer it and confirm the same thread continues.

## 2. Explicit, straightforward request

> Find senior Backend Engineer jobs in Toronto, Canada. Prefer remote roles, use CAD for salary, and focus on Python, Django, and PostgreSQL.

**Check:** The proposed plan should retain the role, location, seniority, work mode, currency, and skills. It should wait for approval before fetching jobs.

## 3. Ambiguous role and region

> Find Engineer jobs in Texas.

**Check:** It should ask what kind of engineer and whether to search statewide or in a city/metro. Reply to the clarification on the same `thread_id`, for example: `Software engineering roles; Austin is fine.` The graph should then present a plan for approval.

## 4. Edit the proposed plan

Start with query 2. When the response is `needs_approval`, edit the search query or scope before any source call.

**Check:** Resume with `{"decision":"edit","edited_query":"Senior Python Backend Engineer Toronto"}`. Choosing `edit` submits the revised plan and counts as approval to proceed; the backend validates it and continues. Use this only when ready for sources to be queried. For comparison, `{"decision":"approve"}` proceeds with the original plan.

## 5. On-site only

> Find on-site Data Analyst jobs in Pune, India, for someone with 3–5 years of experience. Include INR salary information where available.

**Check:** Himalayas should be excluded because its listings are remote-only. The brief should explain salary gaps or source failures instead of inventing pay data.

## 6. Hybrid search and source scope

> Find hybrid Product Manager jobs in Bengaluru, India, at mid-level. Include both local openings and remote roles available in India, but keep their evidence separate.

**Check:** Adzuna results can support local metrics. Himalayas results are remote-only and country-scoped, so they should be labeled supplemental and excluded from city-level demand, pay, and skill counts.

## 7. Sparse or unusual market

> Find principal quantum computing hardware engineer jobs across Iceland.

**Check:** If sources return few relevant listings and no source error, the graph may broaden the query within its configured attempt cap. A sparse or empty result must not produce unsupported hiring conclusions. Check source notes for failures such as an unsupported location response.

## 8. Query compression

To exercise compression without an unusually long prompt, temporarily set `MAX_QUERY_TOKENS=128` in the backend environment and restart the server. Then submit:

> Research mid-level Data Analyst jobs in Bengaluru, India, for a hybrid or remote schedule. Prioritize SQL, Python, dashboard design, stakeholder communication, experimentation, and data quality. Include INR salary information, employer names, posting dates, and links where available. Prefer roles with three to six years of experience, but include adjacent analytics titles if the sources return too few exact matches. Keep remote jobs that are scoped to all of India separate from Bengaluru-specific jobs. Exclude internships, senior leadership, unrelated engineering roles, duplicate listings, expired jobs, and postings without enough detail to establish that they involve analytics. Explain source failures and salary-period uncertainty, and do not infer a hiring outlook from an empty result set.

**Check:** The response should set `query_compressed` to `true` when its estimated query exceeds the temporary threshold. Restore the normal `MAX_QUERY_TOKENS` value after this check.

## Resuming a run

Use the same `thread_id` and `X-User-ID` for follow-up requests. For clarification, post `{"answers":"..."}` to `/api/v1/market-scout/{thread_id}/resume`. For plan review, post either `{"decision":"approve"}` or an edit payload. A plan in `needs_approval` has not queried job sources yet.

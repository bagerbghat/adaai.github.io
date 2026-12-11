# ADAMANTIUM AI — B2B Competitive Intelligence as a Service

An automated competitive intelligence platform that monitors competitors' websites, detects meaningful changes, and delivers AI-powered signals directly to Discord.

## The problem

Sales and RevOps teams lose deals because they don't know what their competitors are doing: pricing changes, new features, hiring signals, or content updates. Manual monitoring is slow, error-prone, and doesn't scale.

## The solution

ADAMANTIUM AI runs a scheduled pipeline that:

1. **Scrapes** public competitor pages (pricing, careers, changelogs, blogs) on a flexible schedule.
2. **Deduplicates** content using SHA-256 hashes to avoid unnecessary LLM calls.
3. **Analyzes** changes with an LLM (Gemini + Groq fallback) using a flexible schema that adapts to any web resource.
4. **Stores** signals in Supabase (PostgreSQL) with Row Level Security (RLS) so each client only sees their own data.
5. **Delivers** alerts to the client's Discord server via webhooks, organized by category (#sales, #marketing, #exec).
6. **Bills** clients through Stripe (Payment Links + webhook with idempotency).

## Tech stack

- **Backend:** Python (httpx, asyncio), Pydantic
- **Database:** Supabase (PostgreSQL) with RLS, Edge Functions (Deno/TypeScript)
- **LLM:** Google Gemini (primary), Groq (fallback)
- **Automation:** GitHub Actions (cron every 4h)
- **Payments:** Stripe (Payment Links + webhook with idempotency)
- **Delivery:** Discord webhooks with rate limiting and batching
- **Frontend:** Static HTML/JS (GitHub Pages) with Supabase Auth

## Key technical decisions

- **Hash-based deduplication:** Avoids calling the LLM when content hasn't changed. Saves cost and latency.
- **LLM fallback:** If Gemini hits a rate limit (429), the system automatically switches to Groq. No downtime.
- **RLS on all tables:** Each client can only read/write their own monitors. The `service_role` key is only used in backend functions.
- **Stripe webhook idempotency:** Every event ID is stored in `processed_events`. Duplicate events are ignored. No double billing.
- **Flexible scheduling:** Clients choose the exact time, timezone, and max checks/day per URL. The system enforces the limits.

## What I learned

- Designing a production-grade data pipeline with free-tier infrastructure.
- Implementing Row Level Security (RLS) in PostgreSQL for multi-tenant SaaS.
- Handling LLM rate limits with fallback strategies.
- Building a Stripe webhook with signature verification and idempotency.
- Automating everything with GitHub Actions (no servers to manage).

## Live demo

The landing page is at [https://bagerbghat.github.io/adaai.github.io/](https://bagerbghat.github.io/adaai.github.io/). The dashboard requires authentication (Supabase Auth).

## Contact

- Email: adaaigithub@gmail.com

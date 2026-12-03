import asyncio
import hashlib
import re
import os
import json
import httpx
from datetime import datetime, timezone, timedelta
from dotenv import load_dotenv
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from supabase import create_client, Client

load_dotenv()

supabase: Client = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_KEY")
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"

DISCORD_MIN_INTERVAL = 2.0
MAX_EMBEDS_PER_MESSAGE = 10


# ============================================================
# MODELOS
# ============================================================
class ScanResult(BaseModel):
    monitor_id: int
    domain: str
    url: str
    status_code: int
    content_hash: str
    has_changed: bool
    cleaned_text: Optional[str] = None


class CompetitiveSignal(BaseModel):
    signal_type: str
    summary: str
    urgency: str = "low"
    raw_excerpt: Optional[str] = None
    confidence: float = 0.5


class PageAnalysis(BaseModel):
    signals: List[CompetitiveSignal]


# ============================================================
# UTILIDADES
# ============================================================
def clean_html_content(html_content: bytes) -> bytes:
    text = html_content.decode("utf-8", errors="ignore")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<script.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.encode("utf-8")


def get_active_monitors() -> list:
    now = datetime.now(timezone.utc).isoformat()
    try:
        resp = (
            supabase.table("monitored_targets")
            .select("*")
            .eq("is_active", True)
            .or_(f"expires_at.is.null,expires_at.gt.{now}")
            .order("priority")
            .execute()
        )
        return resp.data or []
    except Exception as e:
        print(f"[DB Error] No se pudieron cargar monitores: {e}")
        return []


def get_previous_hash(monitor_id: int) -> Optional[str]:
    try:
        resp = (
            supabase.table("price_monitors")
            .select("content_hash")
            .eq("monitor_id", monitor_id)
            .order("checked_at", desc=True)
            .limit(1)
            .execute()
        )
        if resp.data:
            return resp.data[0]["content_hash"]
    except Exception as e:
        print(f"[DB Warning] Historial no disponible para monitor {monitor_id}: {e}")
    return None


def save_scan_to_db(result: ScanResult, vector_name: str):
    try:
        supabase.table("price_monitors").insert({
            "monitor_id": result.monitor_id,
            "domain": result.domain,
            "url": result.url,
            "vector_name": vector_name,
            "content_hash": result.content_hash,
            "raw_text": (result.cleaned_text or "")[:5000],
        }).execute()
    except Exception as e:
        print(f"[DB Error] Fallo al insertar en price_monitors: {e}")


def save_signals_to_db(monitor_id: int, signals: List[CompetitiveSignal]):
    if not signals:
        return
    rows = [{
        "monitor_id": monitor_id,
        "signal_type": s.signal_type,
        "summary": s.summary,
        "urgency": s.urgency,
        "raw_excerpt": (s.raw_excerpt or "")[:2000],
        "confidence": s.confidence,
        "sent_to_discord": False,
    } for s in signals]
    try:
        supabase.table("signals").insert(rows).execute()
    except Exception as e:
        print(f"[DB Error] Fallo al insertar signals: {e}")


# ============================================================
# SCRAPING
# ============================================================
async def check_target(monitor: dict, max_retries: int = 3) -> Optional[ScanResult]:
    monitor_id = monitor["id"]
    domain = monitor["domain"]
    path = monitor.get("path") or "/"
    vector = monitor.get("vector_name") or "general"
    url = f"https://{domain}{path}"

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9,es;q=0.8",
    }

    previous_hash = get_previous_hash(monitor_id)

    async with httpx.AsyncClient(follow_redirects=True, timeout=15.0) as client:
        for attempt in range(max_retries):
            try:
                response = await client.get(url, headers=headers)

                if response.status_code != 200:
                    print(f"[Warning] {url} devolvió HTTP {response.status_code}")
                    return None

                cleaned = clean_html_content(response.content)
                current_hash = hashlib.sha256(cleaned).hexdigest()
                changed = bool(previous_hash and previous_hash != current_hash)

                if changed:
                    print(f"[ALERTA] Cambio en {url} (vector: {vector})")
                elif not previous_hash:
                    print(f"[INFO] Línea base creada para {url}")
                else:
                    print(f"[INFO] Sin cambios en {url}")

                result = ScanResult(
                    monitor_id=monitor_id,
                    domain=domain,
                    url=str(response.url),
                    status_code=response.status_code,
                    content_hash=current_hash,
                    has_changed=changed,
                    cleaned_text=cleaned.decode("utf-8", errors="ignore")[:15000],
                )
                save_scan_to_db(result, vector)
                return result

            except (httpx.TimeoutException, httpx.NetworkError) as net_err:
                print(f"[Retry {attempt+1}/{max_retries}] Red en {url}: {net_err}")
                if attempt == max_retries - 1:
                    print(f"[Error] Sin conexión a {url} tras {max_retries} intentos.")
                    return None
                await asyncio.sleep(2 * (attempt + 1))

            except Exception as e:
                print(f"[Error inesperado] {url}: {e}")
                return None
    return None


# ============================================================
# LLM ADAPTATIVO (Gemini + Groq fallback)
# ============================================================
def build_signal_prompt(url: str, content: str) -> str:
    return f"""You are a competitive intelligence analyst.
Analyze the following web content and extract actionable signals for a B2B sales team.
Focus on: pricing changes, new features/products, hiring signals (expansion),
content updates, partnership announcements, and any change suggesting competitive movement.

URL: {url}

Content:
{content[:12000]}

Return ONLY a valid JSON object with this shape:
{{
  "signals": [
    {{
      "signal_type": "price_change | new_feature | hiring_signal | content_update | partnership | unknown",
      "summary": "1-2 sentence summary in English",
      "urgency": "low | medium | high",
      "raw_excerpt": "short excerpt that justifies the signal",
      "confidence": 0.0-1.0
    }}
  ]
}}
If nothing relevant, return {{"signals": []}}.
Be conservative: only flag signals you can justify with the raw excerpt."""


async def call_gemini(prompt: str) -> Optional[dict]:
    if not GEMINI_API_KEY:
        return None
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"{GEMINI_URL}?key={GEMINI_API_KEY}",
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
                },
            )
            if r.status_code != 200:
                print(f"[Gemini] HTTP {r.status_code}: {r.text[:200]}")
                return None
            data = r.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
    except Exception as e:
        print(f"[Gemini Error] {e}")
        return None


async def call_groq(prompt: str) -> Optional[dict]:
    if not GROQ_API_KEY:
        return None
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={
                    "model": GROQ_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"},
                },
            )
            if r.status_code != 200:
                print(f"[Groq] HTTP {r.status_code}: {r.text[:200]}")
                return None
            data = r.json()
            return json.loads(data["choices"][0]["message"]["content"])
    except Exception as e:
        print(f"[Groq Error] {e}")
        return None


async def analyze_content(url: str, content: str) -> List[CompetitiveSignal]:
    prompt = build_signal_prompt(url, content)
    data = await call_gemini(prompt)
    if not data:
        print("[LLM] Gemini no disponible, usando Groq...")
        data = await call_groq(prompt)
    if not data:
        print("[LLM] Ambos proveedores fallaron.")
        return []
    try:
        parsed = PageAnalysis(**data)
        return parsed.signals
    except Exception as e:
        print(f"[LLM Parse Error] {e}")
        return []


# ============================================================
# DISCORD
# ============================================================
def urgency_color(urgency: str) -> int:
    return {"high": 0xEF4444, "medium": 0xF59E0B}.get(urgency, 0x38BDF8)


def format_discord_embed(signal: dict, monitor: dict) -> dict:
    return {
        "title": f"🚨 {signal['signal_type'].replace('_', ' ').title()}",
        "description": signal["summary"][:2000],
        "color": urgency_color(signal.get("urgency", "low")),
        "fields": [
            {"name": "Competitor", "value": monitor["domain"], "inline": True},
            {"name": "Vector", "value": monitor.get("vector_name", "-"), "inline": True},
            {"name": "Urgency", "value": signal.get("urgency", "low").upper(), "inline": True},
        ],
        "footer": {"text": f"Confidence: {signal.get('confidence', 0.5)} | {monitor.get('path', '/')}"},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


async def send_to_discord(webhook_url: str, embeds: list) -> bool:
    if not webhook_url or not embeds:
        return False
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(webhook_url, json={"embeds": embeds})
            if r.status_code == 429:
                retry_after = r.json().get("retry_after", 5)
                print(f"[Discord] Rate limited, esperando {retry_after}s")
                await asyncio.sleep(retry_after)
                r = await client.post(webhook_url, json={"embeds": embeds})
            return r.status_code in (200, 204)
    except Exception as e:
        print(f"[Discord Error] {e}")
        return False


# ============================================================
# OLEADA CADA 4H (todos los cambios nuevos, agrupados)
# ============================================================
async def flush_pending_signals():
    try:
        resp = (
            supabase.table("signals")
            .select("*, monitored_targets(domain, vector_name, path, webhook_url)")
            .eq("sent_to_discord", False)
            .order("created_at")
            .limit(100)
            .execute()
        )
    except Exception as e:
        print(f"[DB Error] No se pudieron cargar signals pendientes: {e}")
        return

    pending = resp.data or []
    if not pending:
        print("[Oleada 4h] Sin señales nuevas.")
        return

    by_webhook: Dict[str, list] = {}
    for s in pending:
        target = s.get("monitored_targets") or {}
        wh = target.get("webhook_url")
        if wh:
            by_webhook.setdefault(wh, []).append(s)

    for webhook, signals in by_webhook.items():
        for i in range(0, len(signals), MAX_EMBEDS_PER_MESSAGE):
            batch = signals[i:i + MAX_EMBEDS_PER_MESSAGE]
            embeds = [
                format_discord_embed(s, s.get("monitored_targets") or {})
                for s in batch
            ]
            ok = await send_to_discord(webhook, embeds)
            if ok:
                ids = [s["id"] for s in batch]
                try:
                    supabase.table("signals").update({
                        "sent_to_discord": True,
                        "sent_at": datetime.now(timezone.utc).isoformat(),
                    }).in_("id", ids).execute()
                except Exception as e:
                    print(f"[DB Error] No se pudieron marcar signals como enviadas: {e}")
            await asyncio.sleep(DISCORD_MIN_INTERVAL)
    print(f"[Oleada 4h] Enviadas {len(pending)} señales en total.")


# ============================================================
# DIGESTS (DIARIO: medium+high / SEMANAL: solo high)
# ============================================================
def build_daily_digest_prompt(signals: list, period_label: str) -> str:
    signals_text = "\n".join([
        f"- [{s['signal_type']}] {s['summary']} (urgency: {s['urgency']}, competitor: {s.get('monitored_targets', {}).get('domain', '?')})"
        for s in signals
    ])
    return f"""You are a senior competitive intelligence analyst writing a digest for a B2B Sales Director.

Period: {period_label}

Raw signals collected (medium and high urgency):
{signals_text}

Write a concise executive digest in English with:
1. "Headline": one sentence summarizing the most important movement.
2. "Key Movements": 3-5 bullet points grouping related signals.
3. "Sales Action": 1-2 concrete actions the sales team should take today.
4. "Watchlist": competitors or topics to monitor closely.

Return ONLY valid JSON:
{{
  "headline": "...",
  "key_movements": ["...", "..."],
  "sales_action": ["...", "..."],
  "watchlist": ["...", "..."]
}}"""


def build_weekly_digest_prompt(signals: list, period_label: str) -> str:
    signals_text = "\n".join([
        f"- [{s['signal_type']}] {s['summary']} (urgency: {s['urgency']}, competitor: {s.get('monitored_targets', {}).get('domain', '?')})"
        for s in signals
    ])
    return f"""You are a strategic competitive intelligence analyst writing a WEEKLY strategic report for a B2B Sales Director.

Period: {period_label}

Raw HIGH-urgency signals collected this week:
{signals_text}

Write a strategic weekly digest in English with:
1. "Executive Summary": 2-3 sentences on the competitive landscape this week.
2. "Competitive Patterns": recurring themes, repeated moves, emerging threats.
3. "Strategic Recommendations": 2-3 high-level recommendations.
4. "Threat Level": "low | medium | high" with a one-sentence justification.
5. "Next Week Focus": what to monitor next week.

Return ONLY valid JSON:
{{
  "executive_summary": "...",
  "competitive_patterns": ["...", "..."],
  "strategic_recommendations": ["...", "..."],
  "threat_level": {{"level": "low|medium|high", "reason": "..."}},
  "next_week_focus": ["...", "..."]
}}"""


async def generate_digest(signals: list, kind: str, period_label: str) -> Optional[dict]:
    prompt = (
        build_daily_digest_prompt(signals, period_label)
        if kind == "daily"
        else build_weekly_digest_prompt(signals, period_label)
    )
    data = await call_gemini(prompt)
    if not data:
        print(f"[LLM] Gemini no disponible para digest {kind}, usando Groq...")
        data = await call_groq(prompt)
    return data


def format_digest_embed(digest: dict, kind: str, period_label: str, signal_count: int) -> dict:
    if kind == "daily":
        fields = [
            {"name": "📌 Headline", "value": digest.get("headline", "-")[:1024], "inline": False},
            {"name": "🔑 Key Movements", "value": "\n".join(f"• {m}" for m in digest.get("key_movements", []))[:1024] or "-", "inline": False},
            {"name": "🎯 Sales Action", "value": "\n".join(f"• {a}" for a in digest.get("sales_action", []))[:1024] or "-", "inline": False},
            {"name": "👀 Watchlist", "value": ", ".join(digest.get("watchlist", []))[:1024] or "-", "inline": False},
        ]
        title = f"📊 Daily Competitive Digest — {period_label}"
        color = 0x38BDF8
    else:
        threat = digest.get("threat_level", {}) or {}
        fields = [
            {"name": "🧠 Executive Summary", "value": digest.get("executive_summary", "-")[:1024], "inline": False},
            {"name": "📈 Competitive Patterns", "value": "\n".join(f"• {p}" for p in digest.get("competitive_patterns", []))[:1024] or "-", "inline": False},
            {"name": "🚀 Strategic Recommendations", "value": "\n".join(f"• {r}" for r in digest.get("strategic_recommendations", []))[:1024] or "-", "inline": False},
            {"name": "⚠️ Threat Level", "value": f"{threat.get('level', '?').upper()} — {threat.get('reason', '-')}"[:1024], "inline": False},
            {"name": "🔭 Next Week Focus", "value": "\n".join(f"• {n}" for n in digest.get("next_week_focus", []))[:1024] or "-", "inline": False},
        ]
        title = f"🗓️ Weekly Strategic Digest — {period_label}"
        color = 0x8B5CF6

    return {
        "title": title,
        "description": f"Based on **{signal_count}** signals.",
        "color": color,
        "fields": fields,
        "footer": {"text": "ADAMANTIUM AI — Competitive Intelligence"},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


async def send_digests():
    now = datetime.now(timezone.utc)

    # --- DIARIO: medium + high de las últimas 24h ---
    since_24h = (now - timedelta(hours=24)).isoformat()
    try:
        daily_resp = (
            supabase.table("signals")
            .select("*, monitored_targets(domain, vector_name, webhook_url)")
            .gte("created_at", since_24h)
            .in_("urgency", ["medium", "high"])
            .execute()
        )
    except Exception as e:
        print(f"[DB Error] No se pudieron cargar signals para digest diario: {e}")
        daily_resp = None

    if daily_resp and daily_resp.data:
        by_webhook: Dict[str, list] = {}
        for s in daily_resp.data:
            target = s.get("monitored_targets") or {}
            wh = target.get("webhook_url")
            if wh:
                by_webhook.setdefault(wh, []).append(s)

        for webhook, signals in by_webhook.items():
            period_label = now.strftime("%Y-%m-%d")
            digest = await generate_digest(signals, "daily", period_label)
            if digest:
                embed = format_digest_embed(digest, "daily", period_label, len(signals))
                ok = await send_to_discord(webhook, [embed])
                if ok:
                    print(f"[Digest Diario] Enviado ({len(signals)} señales medium/high)")
                await asyncio.sleep(DISCORD_MIN_INTERVAL)
    else:
        print("[Digest Diario] Sin señales medium/high en las últimas 24h.")

    # --- SEMANAL: solo lunes, solo high de los últimos 7 días ---
    if now.weekday() == 0:
        since_7d = (now - timedelta(days=7)).isoformat()
        try:
            weekly_resp = (
                supabase.table("signals")
                .select("*, monitored_targets(domain, vector_name, webhook_url)")
                .gte("created_at", since_7d)
                .eq("urgency", "high")
                .execute()
            )
        except Exception as e:
            print(f"[DB Error] No se pudieron cargar signals para digest semanal: {e}")
            weekly_resp = None

        if weekly_resp and weekly_resp.data:
            by_webhook: Dict[str, list] = {}
            for s in weekly_resp.data:
                target = s.get("monitored_targets") or {}
                wh = target.get("webhook_url")
                if wh:
                    by_webhook.setdefault(wh, []).append(s)

            for webhook, signals in by_webhook.items():
                period_label = f"week {now.isocalendar()[1]} ({now.strftime('%Y')})"
                digest = await generate_digest(signals, "weekly", period_label)
                if digest:
                    embed = format_digest_embed(digest, "weekly", period_label, len(signals))
                    ok = await send_to_discord(webhook, [embed])
                    if ok:
                        print(f"[Digest Semanal] Enviado ({len(signals)} señales high)")
                    await asyncio.sleep(DISCORD_MIN_INTERVAL)
        else:
            print("[Digest Semanal] Sin señales high esta semana.")
    else:
        print(f"[Digest Semanal] Hoy no es lunes (weekday={now.weekday()}). Se omite.")


# ============================================================
# MAIN
# ============================================================
async def main():
    monitors = get_active_monitors()
    if monitors:
        print(f"--- Iniciando ciclo para {len(monitors)} monitores ---")
        tasks = [check_target(m) for m in monitors]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        for monitor, result in zip(monitors, results):
            if not isinstance(result, ScanResult) or not result.has_changed or not result.cleaned_text:
                continue
            print(f"[LLM] Analizando {result.url}...")
            signals = await analyze_content(result.url, result.cleaned_text)
            if signals:
                save_signals_to_db(result.monitor_id, signals)
                print(f"[LLM] {len(signals)} señales guardadas para {result.url}")
    else:
        print("--- No hay monitores activos. ---")

    # 1) Oleada cada 4h: todos los cambios nuevos
    await flush_pending_signals()

    # 2) Digest diario (medium+high) y semanal (solo high, lunes)
    await send_digests()

    print("--- Ciclo completado ---")


if __name__ == "__main__":
    asyncio.run(main())

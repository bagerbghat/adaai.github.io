import asyncio
import hashlib
import re
import os
import json
import httpx
from datetime import datetime, timezone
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

DISCORD_MIN_INTERVAL = 2.0  # segundos entre mensajes por webhook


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
def build_llm_prompt(url: str, content: str) -> str:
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
    prompt = build_llm_prompt(url, content)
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


async def send_to_discord(webhook_url: str, embeds: list):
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


async def flush_pending_signals():
    try:
        resp = (
            supabase.table("signals")
            .select("*, monitored_targets(domain, vector_name, path, webhook_url)")
            .eq("sent_to_discord", False)
            .order("created_at")
            .limit(20)
            .execute()
        )
    except Exception as e:
        print(f"[DB Error] No se pudieron cargar signals pendientes: {e}")
        return

    pending = resp.data or []
    if not pending:
        return

    # Agrupar por webhook
    by_webhook: Dict[str, list] = {}
    for s in pending:
        target = s.get("monitored_targets") or {}
        wh = target.get("webhook_url")
        if not wh:
            continue
        by_webhook.setdefault(wh, []).append(s)

    for webhook, signals in by_webhook.items():
        # Máximo 10 embeds por mensaje (límite Discord)
        for i in range(0, len(signals), 10):
            batch = signals[i:i + 10]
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


# ============================================================
# MAIN
# ============================================================
async def main():
    monitors = get_active_monitors()
    if not monitors:
        print("--- No hay monitores activos. Nada que hacer. ---")
        await flush_pending_signals()
        return

    print(f"--- Iniciando ciclo para {len(monitors)} monitores ---")
    tasks = [check_target(m) for m in monitors]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Analizar solo los que cambiaron
    for monitor, result in zip(monitors, results):
        if not isinstance(result, ScanResult) or not result.has_changed or not result.cleaned_text:
            continue
        print(f"[LLM] Analizando {result.url}...")
        signals = await analyze_content(result.url, result.cleaned_text)
        if signals:
            save_signals_to_db(result.monitor_id, signals)
            print(f"[LLM] {len(signals)} señales guardadas para {result.url}")

    # Enviar pendientes a Discord
    await flush_pending_signals()
    print("--- Ciclo completado ---")


if __name__ == "__main__":
    asyncio.run(main())

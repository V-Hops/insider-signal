"""Daily job: refresh data -> build signals -> log NEW ones -> write/email digest.
Entry point for GitHub Actions: `python -m insider_signal.cli daily`."""
from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage

import pandas as pd

from . import congress_live, forward_log, live_form4, signals, vendor_live

DISCLAIMER = ("Public-record information, not investment advice. Two pre-registered backtests found no "
              "reliable edge in these signals; this log is a forward experiment, not a recommendation.")


def digest(new: pd.DataFrame, f4: pd.DataFrame, cg: pd.DataFrame | None) -> str:
    if new.empty:
        return f"No new signals.\n\n{DISCLAIMER}\n"
    lines = [f"# {len(new)} new signal(s)\n"]
    for r in new.sort_values(["signal", "ticker"]).itertuples():
        d = pd.Timestamp(r.signal_date)
        why = []
        ins = f4[(f4.ticker == r.ticker) & (f4.filing_date == d) & (f4.code == "P")]
        for x in ins.itertuples():
            why.append(f"{x.owner} ({x.title or 'insider'}) bought ${x.value:,.0f} @ {x.price:.2f}, trade {x.trade_date:%Y-%m-%d}")
        if cg is not None:
            c = cg[(cg.ticker == r.ticker) & (cg.disclosure_date == d) & (cg.side == "buy")]
            for x in c.itertuples():
                why.append(f"{x.politician} disclosed a buy of >=${x.amount_low:,.0f}, trade {x.trade_date:%Y-%m-%d}")
        lines.append(f"- **{r.ticker}** · {r.signal} · public {d:%Y-%m-%d}" + ("".join(f"\n    - {w}" for w in why[:4])))
    lines.append(f"\n{DISCLAIMER}\n")
    return "\n".join(lines)


def send_email(subject: str, body: str) -> bool:
    host, user, pw, to = (os.environ.get(k) for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASS", "MAIL_TO"))
    if not all((host, user, pw, to)):
        return False
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, user, to
    msg.set_content(body)
    with smtplib.SMTP_SSL(host, 465) as s:
        s.login(user, pw)
        s.send_message(msg)
    return True


def run(cfg, days_back: int = 7, congress_token: str | None = None, fetch_congress=congress_live.fetch_quiver,
        fetch_prices=vendor_live.fetch_recent):
    f4 = live_form4.update_recent(cfg, days_back=days_back)
    cg = congress_live.update(cfg, congress_token, fetch=fetch_congress) if congress_token else None
    ev = signals.build_all(f4, cg, cfg)
    since = str((pd.Timestamp.today() - pd.Timedelta(days=days_back + 7)).date())
    ev = pd.concat([ev, vendor_live.run(cfg, f4, since, fetch=fetch_prices)], ignore_index=True)
    log = cfg.data_dir / "forward_log.csv"
    new = forward_log.append(ev, log, since=since, cooldown_days=cfg.cooldown_days)
    new_ev = new.assign(signal_date=pd.to_datetime(new.signal_date)) if len(new) else new
    body = digest(new_ev, f4, cg)
    (cfg.data_dir / "digest.md").write_text(body)
    sent = send_email(f"Insider signals: {len(new)} new", body)
    print(body)
    print(f"logged={len(new)} chain_valid={forward_log.verify(log) if log.exists() else True} emailed={sent}")
    return new

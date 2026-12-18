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


def _buyers(f4: pd.DataFrame, ticker: str, d: pd.Timestamp, days: int = 30) -> tuple[float, list[str]]:
    """Officer/director open-market buying in the 30 days to the signal date: total and one line per buyer."""
    f = f4[(f4.ticker == ticker) & (f4.code == "P") & (f4.filing_date <= d) & (f4.filing_date > d - pd.Timedelta(days=days))]
    f = f[f.is_officer.astype(bool) | f.is_director.astype(bool)]
    lines = []
    for owner, g in f.groupby("owner"):
        t = g.title.dropna()
        role = t.iloc[0] if len(t) and str(t.iloc[0]).lower() not in ("nan", "insider", "") else (
            "director" if g.is_director.astype(bool).any() else "officer")
        lines.append((g.value.sum(), f"{owner} ({role}): ${g.value.sum():,.0f}, avg price {g.value.sum() / g.shares.sum():,.2f}"))
    lines.sort(reverse=True)
    return float(f.value.sum()), [x for _, x in lines]


def digest(new: pd.DataFrame, f4: pd.DataFrame, cg: pd.DataFrame | None, vstats: dict | None = None,
           cand_path=None) -> str:
    """Short email: the headline (vendor) signal in full, everything else as counts. All rows are in the log."""
    from .vendor_test import NAME
    head = new[new.signal == NAME] if len(new) else new
    rest = new[new.signal != NAME] if len(new) else new
    gates = pd.read_csv(cand_path) if cand_path is not None and cand_path.exists() else None
    out = []
    if len(head):
        out.append(f"HEADLINE SIGNAL: {len(head)} new (executive buy $100K+, large company, above 200-day average, no insider sale in 90 days)\n")
        for r in head.sort_values("signal_date").itertuples():
            d = pd.Timestamp(r.signal_date)
            total, who = _buyers(f4, r.ticker, d)
            extra = ""
            if gates is not None:
                g = gates[(gates.ticker == r.ticker) & (pd.to_datetime(gates.signal_date) == d)]
                if len(g):
                    g = g.iloc[-1]
                    extra = f" | close {g.close:,.2f} vs 200-day avg {g.ma200:,.2f} (+{g.close / g.ma200 - 1:.0%}) | ${g.dollar_vol / 1e6:,.0f}M traded/day"
            out.append(f"{r.ticker}  public {d:%Y-%m-%d}  insiders bought ${total:,.0f} in 30 days{extra}")
            out += [f"    {w}" for w in who[:4]]
            out.append(f"    https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&type=4&company=&CIK={r.ticker}")
        out.append("")
    else:
        out.append("No headline signals today.\n")
    if vstats:
        if "error" in vstats:
            out.append(f"WARNING: headline signal not checked ({vstats['error']}).")
        elif vstats.get("failed"):
            out.append(f"WARNING: price check failed for {len(vstats['failed'])} candidate(s), retrying next run: {', '.join(vstats['failed'][:10])}")
        else:
            out.append(f"Headline check: {vstats['candidates']} $100K+ buys with no recent insider sale; {vstats['passed']} large and rising.")
    if len(rest):
        c = rest.signal.value_counts()
        out.append("Also logged (no proven edge, not listed): " + ", ".join(f"{k} {v}" for k, v in c.items()))
    out.append(f"\n{DISCLAIMER}")
    return "\n".join(out) + "\n"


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
    vev = vendor_live.run(cfg, f4, since, fetch=fetch_prices)
    vstats = vev.attrs.get("stats", {})
    ev = pd.concat([ev, vev], ignore_index=True)
    log = cfg.data_dir / "forward_log.csv"
    new = forward_log.append(ev, log, since=since, cooldown_days=cfg.cooldown_days)
    new_ev = new.assign(signal_date=pd.to_datetime(new.signal_date)) if len(new) else new
    from .vendor_test import NAME
    body = digest(new_ev, f4, cg, vstats, cfg.data_dir / "vendor_candidates.csv")
    (cfg.data_dir / "digest.md").write_text(body)
    n_head = int((new_ev.signal == NAME).sum()) if len(new_ev) else 0
    problem = bool(vstats.get("failed") or vstats.get("error"))
    # email only when there is something to read: a headline signal, a problem, or the Monday heartbeat
    if n_head or problem or pd.Timestamp.today().weekday() == 0 or os.environ.get("DIGEST_ALWAYS"):
        subj = (f"Insider signal: {n_head} headline hit(s)" if n_head else
                "Insider signal: check needed" if problem else "Insider signal: weekly check-in, no headline hits")
        sent = send_email(subj, body)
    else:
        sent = False
    print(body)
    print(f"logged={len(new)} chain_valid={forward_log.verify(log) if log.exists() else True} emailed={sent}")
    return new

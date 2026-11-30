"""Build the Phase 3 RAG corpus (rag/corpus/docs.jsonl).

Sources (all public, factual game data):
  - dotaconstants (odota) JSON: heroes, hero_abilities, abilities, items —
    one document per hero (with its abilities) and one per item.
  - Liquipedia patch pages for the PATCHES list — one document per patch
    section, so retrieval can cite the exact patch and heading.

Each document: {"text": ..., "source": ..., "kind": hero|item|patch}
Run:  python rag/ingest.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "corpus" / "docs.jsonl"
CONSTANTS = "https://raw.githubusercontent.com/odota/dotaconstants/master/build"
PATCHES = ["7.39", "7.38", "7.37"]
HEADERS = {"User-Agent": "dota2-analytics-portfolio/0.1 (personal RAG corpus)"}


def get_json(url: str) -> dict:
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    return resp.json()


def hero_docs() -> list[dict]:
    heroes = get_json(f"{CONSTANTS}/heroes.json")
    hero_abilities = get_json(f"{CONSTANTS}/hero_abilities.json")
    abilities = get_json(f"{CONSTANTS}/abilities.json")
    docs = []
    for hero in heroes.values():
        name = hero["localized_name"]
        lines = [f"Hero: {name}",
                 f"Primary attribute: {hero['primary_attr']}",
                 f"Attack type: {hero['attack_type']}",
                 f"Roles: {', '.join(hero['roles'])}"]
        for ab_key in hero_abilities.get(hero["name"], {}).get("abilities", []):
            ab = abilities.get(ab_key, {})
            if ab.get("dname") and ab.get("desc"):
                lines.append(f"Ability — {ab['dname']}: {ab['desc']}")
        docs.append({"text": "\n".join(lines),
                     "source": f"dotaconstants hero {name}", "kind": "hero"})
    return docs


def item_docs() -> list[dict]:
    items = get_json(f"{CONSTANTS}/items.json")
    docs = []
    for item in items.values():
        if not item.get("dname"):
            continue
        # Skip bare recipe entries (name + cost only, no usable text) —
        # they pollute retrieval without adding information.
        if not item.get("abilities") and not item.get("lore"):
            continue
        lines = [f"Item: {item['dname']}", f"Cost: {item.get('cost')}"]
        for ab in item.get("abilities", []):
            if ab.get("title") and ab.get("description"):
                lines.append(f"{ab['type'].title()} — {ab['title']}: "
                             f"{ab['description']}")
        for at in item.get("attrib", []):
            if at.get("display") and at.get("value"):
                lines.append(at["display"].replace("{value}", str(at["value"])))
        if item.get("notes"):
            lines.append(f"Notes: {item['notes']}")
        if item.get("lore"):
            lines.append(f"Lore: {item['lore']}")
        docs.append({"text": "\n".join(lines),
                     "source": f"dotaconstants item {item['dname']}",
                     "kind": "item"})
    return docs


def patch_docs() -> list[dict]:
    docs = []
    for patch in PATCHES:
        url = f"https://liquipedia.net/dota2/{patch}"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=60)
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"  patch {patch}: skipped ({exc.__class__.__name__})")
            continue
        soup = BeautifulSoup(resp.text, "html.parser")
        content = soup.select_one(".mw-parser-output")
        if content is None:
            print(f"  patch {patch}: no content block found, skipped")
            continue
        # One document per top-level section keeps patch citations precise.
        section_title = f"General / Introduction"
        buffer: list[str] = []
        for el in content.find_all(["h2", "h3", "p", "li"]):
            if el.name in ("h2", "h3"):
                if buffer:
                    docs.append({"text": f"Patch {patch} — {section_title}\n"
                                         + "\n".join(buffer),
                                 "source": f"Liquipedia patch {patch}: {section_title}",
                                 "kind": "patch"})
                    buffer = []
                section_title = el.get_text(" ", strip=True)
            else:
                text = el.get_text(" ", strip=True)
                if text:
                    buffer.append(text)
        if buffer:
            docs.append({"text": f"Patch {patch} — {section_title}\n"
                                 + "\n".join(buffer),
                         "source": f"Liquipedia patch {patch}: {section_title}",
                         "kind": "patch"})
        print(f"  patch {patch}: sections collected")
        time.sleep(2.0)  # be polite to Liquipedia
    return docs


def main() -> None:
    docs = []
    print("Heroes ...")
    docs += hero_docs()
    print("Items ...")
    docs += item_docs()
    print("Patch notes ...")
    docs += patch_docs()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    kinds = {}
    for d in docs:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    print(f"Wrote {len(docs)} documents to {OUT} — {kinds}")


if __name__ == "__main__":
    main()

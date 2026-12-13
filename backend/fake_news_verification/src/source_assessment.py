"""Source categorisation, independence analysis and verdict policy helpers.

Design notes (important for the academic write-up):

* A domain registry gives a *prior* source **category** (Level 1-5).  It is a
  type label, NOT a trust score, and NOT a guarantee: a familiar domain is not
  automatically trustworthy and an unfamiliar domain is not automatically
  unreliable.  Domains missing from the registry are labelled ``unclassified``
  and treated conservatively as Level 5 until the user adds them.
* The LLM later judges whether a *specific page* is primary or secondary
  evidence for a *specific claim*; ``effective_category`` combines both signals.
* No numeric "reliability score" is produced.  Sources are described by
  category, relevance, directness and independence.
* Independence is analysed explicitly: pages from the same publisher, pages with
  near-identical text, and pages the LLM flags as republishing another source
  are merged into one independence group, so five outlets repeating one press
  release count as ONE confirmation.
"""

import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

from .schemas import SOURCE_LEVELS, EvidenceItem, SourceCategory, SourceRecord

                                                                               
                                                                               
                                                                               
                                    
_REGISTRY: Dict[str, Tuple[SourceCategory, str]] = {}


def _add(category: SourceCategory, entries: Dict[str, str]) -> None:
    for domain, name in entries.items():
        _REGISTRY[domain] = (category, name)


                                                                                 
_add("primary", {
    "pib.gov.in": "Press Information Bureau, Government of India",
    "isro.gov.in": "Indian Space Research Organisation",
    "rbi.org.in": "Reserve Bank of India",
    "eci.gov.in": "Election Commission of India",
    "sci.gov.in": "Supreme Court of India",
    "mospi.gov.in": "Ministry of Statistics and Programme Implementation",
    "data.gov.in": "Open Government Data Platform India",
    "india.gov.in": "National Portal of India",
    "indiacode.nic.in": "India Code",
    "egazette.gov.in": "The Gazette of India",
    "sebi.gov.in": "Securities and Exchange Board of India",
    "census.gov": "US Census Bureau",
    "bls.gov": "US Bureau of Labor Statistics",
    "whitehouse.gov": "The White House",
    "supremecourt.gov": "Supreme Court of the United States",
    "nasa.gov": "NASA",
    "nih.gov": "US National Institutes of Health",
    "cdc.gov": "US Centers for Disease Control and Prevention",
    "fda.gov": "US Food and Drug Administration",
    "europa.eu": "European Union",
    "gov.uk": "UK Government",
    "ons.gov.uk": "UK Office for National Statistics",
    "esa.int": "European Space Agency",
    "who.int": "World Health Organization",
    "un.org": "United Nations",
    "imf.org": "International Monetary Fund",
    "worldbank.org": "The World Bank",
    "oecd.org": "OECD",
    "wto.org": "World Trade Organization",
    "iaea.org": "International Atomic Energy Agency",
    "iau.org": "International Astronomical Union",
})

                                                                         
_add("institutional", {
    "nature.com": "Nature Portfolio",
    "science.org": "Science (AAAS)",
    "thelancet.com": "The Lancet",
    "nejm.org": "New England Journal of Medicine",
    "bmj.com": "The BMJ",
    "pnas.org": "PNAS",
    "arxiv.org": "arXiv (preprint server)",
    "pubmed.ncbi.nlm.nih.gov": "PubMed",
    "ncbi.nlm.nih.gov": "NCBI",
    "unesco.org": "UNESCO",
    "unicef.org": "UNICEF",
    "icrc.org": "International Committee of the Red Cross",
    "amnesty.org": "Amnesty International",
    "hrw.org": "Human Rights Watch",
    "brookings.edu": "Brookings Institution",
    "pewresearch.org": "Pew Research Center",
    "prsindia.org": "PRS Legislative Research",
    "icrier.org": "ICRIER",
    "ncaer.org": "NCAER",
                                                                                
    "britannica.com": "Encyclopaedia Britannica",
    "rmg.co.uk": "Royal Museums Greenwich",
    "planetary.org": "The Planetary Society",
    "nationalacademies.org": "US National Academies of Sciences",
    "royalsociety.org": "The Royal Society",
    "aas.org": "American Astronomical Society",
    "aps.org": "American Physical Society",
    "nhm.ac.uk": "Natural History Museum, London",
})

                                                  
_add("journalism", {
    "reuters.com": "Reuters", "apnews.com": "Associated Press", "bbc.com": "BBC", "bbc.co.uk": "BBC",
    "nytimes.com": "The New York Times", "washingtonpost.com": "The Washington Post",
    "theguardian.com": "The Guardian", "wsj.com": "The Wall Street Journal", "ft.com": "Financial Times",
    "bloomberg.com": "Bloomberg", "economist.com": "The Economist", "aljazeera.com": "Al Jazeera",
    "npr.org": "NPR", "pbs.org": "PBS", "cbsnews.com": "CBS News", "nbcnews.com": "NBC News",
    "abcnews.go.com": "ABC News", "usatoday.com": "USA Today", "latimes.com": "Los Angeles Times",
    "dw.com": "Deutsche Welle", "france24.com": "France 24", "cnbc.com": "CNBC", "time.com": "TIME",
    "propublica.org": "ProPublica", "theatlantic.com": "The Atlantic", "cnn.com": "CNN",
    "thehindu.com": "The Hindu", "thehindubusinessline.com": "The Hindu BusinessLine",
    "indianexpress.com": "The Indian Express", "hindustantimes.com": "Hindustan Times",
    "timesofindia.indiatimes.com": "The Times of India", "economictimes.indiatimes.com": "The Economic Times",
    "ndtv.com": "NDTV", "livemint.com": "Mint", "business-standard.com": "Business Standard",
    "theprint.in": "ThePrint", "scroll.in": "Scroll.in", "thewire.in": "The Wire",
    "deccanherald.com": "Deccan Herald", "tribuneindia.com": "The Tribune", "telegraphindia.com": "The Telegraph (India)",
    "indiatoday.in": "India Today", "newindianexpress.com": "The New Indian Express",
    "moneycontrol.com": "Moneycontrol", "ptinews.com": "Press Trust of India", "aninews.in": "ANI",
    "frontline.thehindu.com": "Frontline",
                                                
    "nationalgeographic.com": "National Geographic", "scientificamerican.com": "Scientific American",
    "smithsonianmag.com": "Smithsonian Magazine", "newscientist.com": "New Scientist",
    "sciencenews.org": "Science News", "space.com": "Space.com", "livescience.com": "Live Science",
    "skyandtelescope.org": "Sky & Telescope", "astronomy.com": "Astronomy Magazine",
    "theconversation.com": "The Conversation",
})

                                                   
_add("fact_check", {
    "snopes.com": "Snopes", "politifact.com": "PolitiFact", "factcheck.org": "FactCheck.org",
    "fullfact.org": "Full Fact", "boomlive.in": "BOOM", "altnews.in": "Alt News", "factly.in": "Factly",
    "vishvasnews.com": "Vishvas News", "newschecker.in": "Newschecker", "factcheck.afp.com": "AFP Fact Check",
    "leadstories.com": "Lead Stories", "checkyourfact.com": "Check Your Fact",
})

                                                                                          
_add("supplementary", {
    "wikipedia.org": "Wikipedia (user-generated)", "x.com": "X (social media)", "twitter.com": "X / Twitter (social media)",
    "facebook.com": "Facebook (social media)", "instagram.com": "Instagram (social media)",
    "reddit.com": "Reddit (forum)", "quora.com": "Quora (forum)", "youtube.com": "YouTube (user-generated)",
    "medium.com": "Medium (blog platform)", "substack.com": "Substack (blog platform)",
    "blogspot.com": "Blogspot (blog)", "wordpress.com": "WordPress.com (blog)", "tumblr.com": "Tumblr (blog)",
    "t.me": "Telegram (social media)", "linkedin.com": "LinkedIn (social media)", "tiktok.com": "TikTok (social media)",
})

                                         
_GOV_RE = re.compile(
    r"(\.|^)(gov|mil)$|(\.|^)gov\.[a-z]{2}$|\.nic\.in$|\.gov\.in$|\.gc\.ca$|\.gouv\.[a-z]{2}$|\.go\.[a-z]{2}$"
)
_EDU_RE = re.compile(r"\.edu$|\.edu\.[a-z]{2}$|\.ac\.[a-z]{2}$")


def register_domain(domain: str, category: SourceCategory, display_name: Optional[str] = None) -> None:
    """Add or override a registry entry (e.g. for a local publisher)."""
    d = domain.lower().lstrip(".")
    if d.startswith("www."):
        d = d[4:]
    _REGISTRY[d] = (category, display_name or d)


                                                                               
                
                                                                               
def extract_domain(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _registry_lookup(domain: str) -> Optional[Tuple[str, Tuple[SourceCategory, str]]]:
    parts = domain.split(".")
    for i in range(len(parts) - 1):                                            
        candidate = ".".join(parts[i:])
        if candidate in _REGISTRY:
            return candidate, _REGISTRY[candidate]
    return None


def classify_domain(url: str) -> Tuple[SourceCategory, str, str]:
    """Return ``(category, publisher_name, basis)`` for a URL.

    ``basis`` always states how the category was derived so the report can be
    honest about it.
    """
    domain = extract_domain(url)
    path = (urlparse(url).path or "").lower()
    if not domain:
        return "unclassified", "Unknown publisher", "URL had no recognisable domain"

    hit = _registry_lookup(domain)
    if hit:
        matched, (cat, name) = hit
        if "/fact-check" in path or "/fact_check" in path or "/factcheck" in path:
            if cat == "journalism":
                return "fact_check", f"{name} (fact-check section)", f"curated registry ({matched}) + fact-check URL path"
        return cat, name, f"curated domain registry ({matched})"
    if _GOV_RE.search(domain):
        return "primary", domain, "government / official domain pattern (not verified individually)"
    if _EDU_RE.search(domain):
        return "institutional", domain, "academic domain pattern (not verified individually)"
    return "unclassified", domain, "domain not in the curated registry; treated as supplementary until classified"


def effective_category(domain_category: SourceCategory, evidence_type: str) -> SourceCategory:
    """Combine the domain prior with the LLM's page-level primary/secondary judgement."""
    if domain_category == "primary" and evidence_type == "secondary":
        return "institutional"                                                         
    if domain_category == "institutional" and evidence_type == "primary":
        return "primary"                                                 
    return domain_category


def source_level(category: str) -> int:
    return SOURCE_LEVELS.get(category, 5)


def is_weak_category(category: str) -> bool:
    """Level-5 sources may lead investigation but cannot independently settle important conclusions."""
    return category in ("supplementary", "unclassified")


                                                                               
                                    
                                                                               
_TRACKING_PARAMS = re.compile(r"^(utm_|fbclid|gclid|mc_|ref$|ref_|igshid|cmpid|ocid|ncid)", re.I)


def normalize_url(url: str) -> str:
    """Canonical form used to detect duplicate pages."""
    from urllib.parse import parse_qsl, urlencode

    p = urlparse((url or "").strip())
    host = (p.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    path = re.sub(r"/+$", "", p.path) or ""
    query = urlencode(sorted((k, v) for k, v in parse_qsl(p.query) if not _TRACKING_PARAMS.match(k)))
    return f"{host}{path}" + (f"?{query}" if query else "")


def is_http_url(url: str) -> bool:
    return urlparse(url or "").scheme in ("http", "https") and bool(extract_domain(url))


                                                                               
                       
                                                                               
def _shingles(text: str, n: int = 5, limit: int = 4000) -> Set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower()[:limit * 2])[: limit // 5 * 5 or 1]
    return {" ".join(words[i : i + n]) for i in range(max(len(words) - n + 1, 0))}


def text_overlap(a: str, b: str) -> float:
    """Containment-style overlap of 5-word shingles (0..1)."""
    sa, sb = _shingles(a), _shingles(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / min(len(sa), len(sb))


class _UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def group_independent_sources(
    sources: Sequence[SourceRecord],
    republish_links: Optional[Dict[str, str]] = None,
    overlap_threshold: float = 0.5,
) -> Dict[str, str]:
    """Return ``{source_id: group_label}``; sources sharing a label are NOT independent.

    Merges (1) same registrable domain, (2) near-identical text and (3)
    republication links reported by the LLM (``republish_links``: id -> id).
    """
    ids = [s.source_id for s in sources]
    uf = _UnionFind(ids)
    by_id = {s.source_id: s for s in sources}
    for i, a in enumerate(sources):
        for b in sources[i + 1 :]:
            if a.domain == b.domain or text_overlap(a.retrieved_text, b.retrieved_text) >= overlap_threshold:
                uf.union(a.source_id, b.source_id)
    for src, target in (republish_links or {}).items():
        if src in by_id and target in by_id and src != target:
            uf.union(src, target)
    labels: Dict[str, str] = {}
    out: Dict[str, str] = {}
    for sid in ids:
        root = uf.find(sid)
        labels.setdefault(root, f"G{len(labels) + 1}")
        out[sid] = labels[root]
    return out


def count_independent_groups(items: Sequence[EvidenceItem]) -> int:
    return len({e.independence_group for e in items if e.independence_group})

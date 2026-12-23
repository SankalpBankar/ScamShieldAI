
import ipaddress
import re
from urllib.parse import urlsplit

import tldextract


# Avoid downloading the public suffix list during execution.
extract_domain = tldextract.TLDExtract(suffix_list_urls=())

SUSPICIOUS_WORDS = [
    "login", "verify", "account", "update", "secure",
    "banking", "password", "confirm", "wallet", "signin",
    "payment", "free", "bonus", "claim", "suspend",
]

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "is.gd",
    "goo.gl", "ow.ly", "buff.ly", "cutt.ly",
}


def extract_features(url: str) -> dict:
    """Extract numerical features from a URL."""

    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string.")

    url = url.strip()

    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url

    parsed = urlsplit(url)
    hostname = (parsed.hostname or "").lower()

    if not hostname:
        raise ValueError("Could not extract a valid hostname.")

    extracted = extract_domain(hostname)

    try:
        ipaddress.ip_address(hostname)
        has_ip = 1
    except ValueError:
        has_ip = 0

    url_lower = url.lower()

    try:
        port = parsed.port
    except ValueError:
        port = None

    suspicious_word_count = sum(
        word in url_lower for word in SUSPICIOUS_WORDS
    )

    features = {
        "url_length": len(url),
        "hostname_length": len(hostname),
        "path_length": len(parsed.path),
        "query_length": len(parsed.query),
        "dot_count": url.count("."),
        "hyphen_count": url.count("-"),
        "at_count": url.count("@"),
        "question_count": url.count("?"),
        "ampersand_count": url.count("&"),
        "equal_count": url.count("="),
        "underscore_count": url.count("_"),
        "percent_count": url.count("%"),
        "digit_count": sum(c.isdigit() for c in url),
        "letter_count": sum(c.isalpha() for c in url),
        "slash_count": url.count("/"),
        "https": int(parsed.scheme.lower() == "https"),
        "has_ip": has_ip,
        "subdomain_count": len(
            [part for part in extracted.subdomain.split(".") if part]
        ),
        "domain_length": len(extracted.domain),
        "tld_length": len(extracted.suffix),
        "suspicious_word_count": suspicious_word_count,
        "is_shortener": int(hostname in SHORTENERS),
        "has_port": int(port is not None),
        "has_fragment": int(bool(parsed.fragment)),
        "has_punycode": int("xn--" in hostname),
        "has_encoded_chars": int("%" in url),
    }

    return features


if __name__ == "__main__":
    test_urls = [
        "https://www.google.com",
        "http://192.168.1.1/login",
        "https://secure-account-verify.example.com/update",
        "https://bit.ly/example",
    ]

    for test_url in test_urls:
        print("\nURL:", test_url)
        for feature, value in extract_features(test_url).items():
            print(f"{feature}: {value}")

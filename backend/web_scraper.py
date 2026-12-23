
import socket
import time

from collections import deque
from ipaddress import ip_address
from urllib.parse import urlparse, urljoin, urldefrag
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup


# =====================================
# JARVIS CRAWLER CONFIGURATION
# =====================================

MAX_PAGE_SIZE = 5 * 1024 * 1024
MAX_PAGES = 10
MAX_REDIRECTS = 4

REQUEST_DELAY = 1.5
REQUEST_TIMEOUT = 20

USER_AGENT = "JARVIS-Government-RAG/1.0"

ALLOWED_DOMAINS = ("gov.in", "nic.in")

session = requests.Session()
session.headers.update({
    "User-Agent": USER_AGENT
})


# =====================================
# GOVERNMENT DOMAIN VALIDATION
# =====================================

def validate_government_url(url):

    parsed = urlparse(url)

    if parsed.scheme != "https":
        raise ValueError("Only HTTPS websites are allowed")

    hostname = (parsed.hostname or "").lower()

    if not hostname:
        raise ValueError("Invalid website hostname")

    if not any(
        hostname == domain or hostname.endswith("." + domain)
        for domain in ALLOWED_DOMAINS
    ):
        raise ValueError("Only .gov.in and .nic.in websites are allowed")

    if parsed.username or parsed.password:
        raise ValueError("URLs containing credentials are not allowed")

    if parsed.port not in (None, 443):
        raise ValueError("Only HTTPS port 443 is allowed")

    try:
        addresses = socket.getaddrinfo(
            hostname,
            443,
            type=socket.SOCK_STREAM
        )

        for address in addresses:
            ip = ip_address(address[4][0])

            if not ip.is_global:
                raise ValueError(
                    "Non-public IP address blocked"
                )

    except socket.gaierror:
        raise ValueError("Unable to resolve website hostname")

    return hostname


# =====================================
# ROBOTS.TXT VALIDATION
# =====================================

def check_robots_permission(url):

    parsed = urlparse(url)

    robots_url = (
        f"https://{parsed.netloc}/robots.txt"
    )

    try:
        response = session.get(
            robots_url,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=False
        )

        print(
            "Robots.txt HTTP Status:",
            response.status_code
        )

        if response.status_code == 404:
            return True

        if response.status_code != 200:
            return False

        parser = RobotFileParser()
        parser.set_url(robots_url)
        parser.parse(response.text.splitlines())

        return parser.can_fetch(
            USER_AGENT,
            url
        )

    except requests.RequestException:
        return False


# =====================================
# SINGLE PAGE SCRAPER
# =====================================

def scrape_website(url):

    hostname = validate_government_url(url)

    current_url = url

    # Follow limited same-host redirects
    for redirect_count in range(MAX_REDIRECTS + 1):

        # Validate every destination before requesting it
        destination_hostname = validate_government_url(
            current_url
        )

        if destination_hostname != hostname:
            raise ValueError(
                "Cross-domain redirect blocked"
            )

        if not check_robots_permission(current_url):
            raise ValueError(
                f"Robots.txt does not permit crawling: {current_url}"
            )

        response = session.get(
            current_url,
            timeout=REQUEST_TIMEOUT,
            stream=True,
            allow_redirects=False
        )

        print("Requested URL:", current_url)
        print("HTTP Status:", response.status_code)

        # Handle redirects
        if response.status_code in (
            301, 302, 303, 307, 308
        ):

            location = response.headers.get("Location")
            response.close()

            if not location:
                raise ValueError(
                    "Redirect response has no Location header"
                )

            if redirect_count == MAX_REDIRECTS:
                raise ValueError("Too many redirects")

            next_url = urljoin(
                current_url,
                location
            )

            next_url = urldefrag(next_url).url

            next_hostname = validate_government_url(
                next_url
            )

            if next_hostname != hostname:
                raise ValueError(
                    "Cross-domain redirect blocked"
                )

            print("Redirect destination:", next_url)

            current_url = next_url
            continue

        try:

            print("Final URL:", response.url)

            if response.status_code != 200:
                raise ValueError(
                    f"Website returned HTTP {response.status_code}"
                )

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            print("Content-Type:", content_type)

            if "text/html" not in content_type:
                raise ValueError(
                    "Only HTML webpages are supported"
                )

            content_length = response.headers.get(
                "Content-Length"
            )

            if (
                content_length
                and int(content_length) > MAX_PAGE_SIZE
            ):
                raise ValueError(
                    "Webpage exceeds 5 MB limit"
                )

            content = response.raw.read(
                MAX_PAGE_SIZE + 1,
                decode_content=True
            )

            if len(content) > MAX_PAGE_SIZE:
                raise ValueError(
                    "Webpage exceeds 5 MB limit"
                )

        finally:
            response.close()

        # Extract HTML content
        soup = BeautifulSoup(
            content,
            "html.parser"
        )

        for element in soup([
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "noscript",
            "iframe"
        ]):
            element.decompose()

        title = (
            soup.title.get_text(strip=True)
            if soup.title
            else "Government Webpage"
        )

        text = soup.get_text(
            separator="\n",
            strip=True
        )

        # Extract same-host links
        links = []

        current_domain = urlparse(
            current_url
        ).netloc.lower()

        for anchor in soup.find_all(
            "a",
            href=True
        ):

            absolute_url = urljoin(
                current_url,
                anchor["href"]
            )

            absolute_url = urldefrag(
                absolute_url
            ).url

            parsed = urlparse(absolute_url)

            if (
                parsed.scheme == "https"
                and parsed.netloc.lower() == current_domain
            ):
                links.append(absolute_url)

        return {
            "title": title,
            "url": current_url,
            "content": text,
            "links": list(set(links))
        }

    raise ValueError("Unable to resolve website redirects")


# =====================================
# MULTI-PAGE WEBSITE CRAWLER
# =====================================

def crawl_website(start_url, max_pages=MAX_PAGES):

    if not 1 <= max_pages <= MAX_PAGES:
        raise ValueError(
            f"Maximum pages must be between 1 and {MAX_PAGES}"
        )

    root_hostname = validate_government_url(
        start_url
    )

    queue = deque([start_url])

    visited = set()
    extracted_pages = []

    print("\nJARVIS GOVERNMENT WEBSITE CRAWLER")
    print("=" * 45)

    while queue and len(visited) < max_pages:

        current_url = queue.popleft()

        if current_url in visited:
            continue

        try:

            current_hostname = validate_government_url(
                current_url
            )

            if current_hostname != root_hostname:
                continue

            print("\nScraping:", current_url)

            page = scrape_website(current_url)

            visited.add(current_url)

            if page["content"].strip():

                extracted_pages.append(page)

                print("Extracted:", page["title"])
                print(
                    "Characters:",
                    len(page["content"])
                )

            for link in page["links"]:

                if (
                    link not in visited
                    and link not in queue
                    and len(visited) + len(queue) < max_pages
                ):
                    queue.append(link)

            time.sleep(REQUEST_DELAY)

        except Exception as error:

            visited.add(current_url)

            print("Skipped:", current_url)
            print("Reason:", error)

    print("\nCRAWLING COMPLETED")
    print("=" * 45)
    print("Pages visited:", len(visited))
    print("Pages extracted:", len(extracted_pages))

    return extracted_pages


# =====================================
# TEST
# =====================================

if __name__ == "__main__":

    website = "https://www.pib.gov.in/"

    pages = crawl_website(
        website,
        max_pages=5
    )

    for page in pages:

        print("\nPAGE TITLE:", page["title"])
        print("PAGE URL:", page["url"])
        print("CONTENT PREVIEW:")
        print(page["content"][:500])

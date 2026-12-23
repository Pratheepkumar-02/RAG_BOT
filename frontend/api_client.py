
import os
import requests

from dotenv import load_dotenv

load_dotenv()

# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
)

REQUEST_TIMEOUT = 180


# --------------------------------------------------
# COMMON API REQUEST HANDLER
# --------------------------------------------------

def handle_response(response):

    try:
        response.raise_for_status()
        return response.json()

    except requests.exceptions.HTTPError:

        try:
            error_data = response.json()
            error_message = error_data.get(
                "detail",
                response.text
            )
        except ValueError:
            error_message = response.text

        raise Exception(
            f"API Error ({response.status_code}): "
            f"{error_message}"
        )

    except ValueError:
        raise Exception("Backend returned an invalid JSON response.")


# --------------------------------------------------
# BACKEND HEALTH CHECK
# --------------------------------------------------

def check_backend():

    try:

        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=10
        )

        return response.status_code == 200

    except requests.RequestException:
        return False


# --------------------------------------------------
# DOCUMENT UPLOAD
# --------------------------------------------------

def upload_document(uploaded_file):

    try:

        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "application/octet-stream"
            )
        }

        response = requests.post(
            f"{API_BASE_URL}/upload",
            files=files,
            timeout=REQUEST_TIMEOUT
        )

        return handle_response(response)

    except requests.RequestException as error:
        raise Exception(
            f"Document upload connection failed: {error}"
        )


# --------------------------------------------------
# JARVIS QUESTION ANSWERING
# --------------------------------------------------

def ask_jarvis(question, top_k=3):

    try:

        payload = {
            "question": question,
            "top_k": top_k
        }

        response = requests.post(
            f"{API_BASE_URL}/ask",
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        result = handle_response(response)

        # Ensure status fields are available
        result.setdefault("crag_status", "unknown")
        result.setdefault("self_rag_status", "unknown")

        return result

    except requests.Timeout:
        raise Exception(
            "JARVIS request timed out. Please try again."
        )

    except requests.RequestException as error:
        raise Exception(
            f"JARVIS connection failed: {error}"
        )


# --------------------------------------------------
# DOCUMENT SEARCH
# --------------------------------------------------

def search_documents(question, top_k=3):

    try:

        payload = {
            "question": question,
            "top_k": top_k
        }

        response = requests.post(
            f"{API_BASE_URL}/search",
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        return handle_response(response)

    except requests.RequestException as error:
        raise Exception(
            f"Document search failed: {error}"
        )


# --------------------------------------------------
# WEBSITE CRAWLING
# --------------------------------------------------

def crawl_website(url, max_pages=5):

    try:

        payload = {
            "url": url,
            "max_pages": max_pages
        }

        response = requests.post(
            f"{API_BASE_URL}/crawl",
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        return handle_response(response)

    except requests.Timeout:
        raise Exception(
            "Website crawling timed out. Please try again."
        )

    except requests.RequestException as error:
        raise Exception(
            f"Website crawling failed: {error}"
        )


# --------------------------------------------------
# SINGLE WEBSITE SCRAPING
# --------------------------------------------------

def scrape_website(url):

    try:

        payload = {
            "url": url
        }

        response = requests.post(
            f"{API_BASE_URL}/scrape",
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        return handle_response(response)

    except requests.Timeout:
        raise Exception(
            "Website scraping timed out. Please try again."
        )

    except requests.RequestException as error:
        raise Exception(
            f"Website scraping failed: {error}"
        )


# --------------------------------------------------
# LOCAL TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("\nJARVIS API CLIENT TEST")
    print("=" * 50)

    if check_backend():
        print("Backend Status: Connected")
    else:
        print("Backend Status: Not Connected")

    print("\nAPI Base URL:", API_BASE_URL)

    print("\nAPI CLIENT TEST COMPLETED")

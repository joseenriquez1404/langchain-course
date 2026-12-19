import asyncio
import os
import ssl
from typing import Any, Dict, List
import certifi
import re
import requests
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap
from logger import (Colors, log_error, log_header, log_info, log_success, log_warning)

load_dotenv()

ssl_context = ssl.create_default_context(cafile = certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2",
    request_options={"retry": {"initial": 4, "maximum": 60, "multiplier": 2}},
)

vector_store = PineconeVectorStore(index_name = os.environ["INDEX_NAME"], embedding = embeddings)
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(max_depth = 5, max_breadth = 20, max_pages = 1000)
tavily_crawl = TavilyCrawl()

LLMS_TEXT = "https://docs.langchain.com/llms.txt"

def get_documentation_urls() -> List[str]:
    """Find every Langchain Python docs page through the site's llms.txt"""
    llms_txt = requests.get(LLMS_TEXT, timeout = 30).text
    python_line = next(line for line in llms_txt.splitlines() if "Build / Python" in line)
    python_index = re.search(r"\((https://\S+?\.txt)\)", python_line).group(1)
    index = requests.get(python_index, timeout = 30).text
    urls = re.findall(r"\((https://docs\.langchain\.com/\S+?\.md)\)", index)
    return [url for url in urls if "/oss/python/" in url]

def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    """Split the URLs into batches for TavilyExtract"""
    return [urls[i: i + chunk_size] for i in range(0, len(urls), chunk_size)]

async def extract_batch(urls: List[str], batch_number: int) -> List[Dict[str, Any]]:
    """Extract one batch of URLs with TavilyExtract"""
    log_info(f"TavilyExtract: Processing batch {batch_number} with {len(urls)} URLs")
    response = await tavily_extract.ainvoke(input = {"urls": urls})
    results = response.get("results", [])
    log_success(f"TavilyExtract: Batch {batch_number} completed with {len(results)} results")
    return results

async def async_extract(url_batches: List[List[str]]) -> List[Document]:
    """Extract all batches concurrently and turn each page into a LangChain document"""
    log_header("Document Extraction: Starting TavilyExtract for all batches")
    tasks = [extract_batch(batch, i + 1) for i, batch in enumerate(url_batches)]
    results = await asyncio.gather(*tasks, return_exceptions = True)

    all_docs = []
    for batch_num, batch_results in enumerate(results, start = 1):
        if isinstance(batch_results, Exception):
            log_error(f"TavilyExtract: Batch {batch_num} failed with error: {batch_results}")
            continue
        for result in batch_results:
            if not result.get("raw_content"):
                log_warning(f"TavilyExtract: Batch {batch_num} returned a result with no raw_content for URL: {result.get('url')}")
                continue
            all_docs.append(
                Document(
                    page_content = result["raw_content"],
                    metadata = {"source": result["url"]},

                )
            )
    log_success(f"TavilyExtract: Successfully extracted {len(all_docs)} documents from all batches")
    return all_docs

async def main():
    """
    Main async function to orchestrate the entire process.
    """
    log_header("Document Ingestion: Starting the ingestion process")
    log_info("Fetching documentation URLs from llms.txt")

    urls = get_documentation_urls()
    log_success(f"Fetched {len(urls)} documentation URLs")

    url_batches = chunk_urls(urls, chunk_size = 20)
    all_docs = await async_extract(url_batches)

    log_header("Document Ingestion: Starting text splitting")
    log_info(
        f" Text splitter: Splitting {len(all_docs)} documents into chunks of 4000 characters with 200 character overlap"
    )

    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 4000, chunk_overlap = 200)
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(f"Text splitter: Successfully split into {len(splitted_docs)} chunks")

if __name__ == "__main__":
    asyncio.run(main())
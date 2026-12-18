"""Self-contained evaluation environments and scoring."""
from urllib.parse import quote


def data_url(html: str) -> str:
    return "data:text/html;charset=utf-8," + quote(html)

import urllib.request
import os

url = "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/3f316cd3-d8b4-4557-a684-dabb9aeb4086"
req = urllib.request.Request(
    url,
    headers={'User-Agent': 'Mozilla/5.0'}
)

try:
    print(f"Testing URL: {url}")
    with urllib.request.urlopen(req) as response:
        print(f"Status Code: {response.getcode()}")
        print(f"Content Type: {response.info().get_content_type()}")
        print(f"Size: {response.info().get('Content-Length')}")
except Exception as e:
    print(f"Failed: {e}")

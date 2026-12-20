"""Read members of a remote zip by HTTP range requests (no full download)."""

import io
import sys
import urllib.request
import zipfile

URL = "https://zenodo.org/records/10047292/files/Totalsegmentator_dataset_v201.zip?download=1"


class RFile(io.RawIOBase):
    def __init__(s, url):
        s.url = url
        s.pos = 0
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"))
        s.size = int(r.headers["Content-Length"])

    def seekable(s):
        return True

    def readable(s):
        return True

    def tell(s):
        return s.pos

    def seek(s, o, w=0):
        s.pos = {0: o, 1: s.pos + o, 2: s.size + o}[w]
        return s.pos

    def read(s, n=-1):
        if n < 0:
            n = s.size - s.pos
        if n == 0:
            return b""
        req = urllib.request.Request(s.url, headers={"Range": f"bytes={s.pos}-{s.pos + n - 1}"})
        b = urllib.request.urlopen(req).read()
        s.pos += len(b)
        return b

    def readinto(s, b):
        d = s.read(len(b))
        b[: len(d)] = d
        return len(d)


f = io.BufferedReader(RFile(URL), buffer_size=1 << 20)
z = zipfile.ZipFile(f)
if sys.argv[1] == "list":
    names = z.namelist()
    print(len(names))
    [print(n) for n in names if n.count("/") <= 1][:20]
    open("/tmp/ts/names.txt", "w").write("\n".join(names))
else:
    for n in sys.argv[2:]:
        z.extract(n, "/tmp/ts/x")
        print("got", n)

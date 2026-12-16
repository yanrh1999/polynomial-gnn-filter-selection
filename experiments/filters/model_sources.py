"""Source locations for the local model adapters."""

UPSTREAM = {
    "bernnet": {
        "directory": "BernNet",
        "url": "https://github.com/ivam-he/BernNet",
        "revision": "79ef2bab5930477a12795f9c8530eb685e7c9262",
        "files": ("NodeClassification/models.py", "NodeClassification/Bernpro.py"),
    },
    "chebnetii": {
        "directory": "ChebNetII",
        "url": "https://github.com/ivam-he/ChebNetII",
        "revision": "ded6c18cbe9673234071031767d17826ad632aca",
        "files": ("main/models.py", "main/ChebnetII_pro.py", "main/Chebbase_pro.py", "main/utils.py"),
    },
}

import os
import subprocess
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "neuralnetwork" / "build"))
import tensebots  # built by `make python`

server = FastAPI(title="TenseBots")
tok = tensebots.tokenizer(32, 16)


def pythoncppbridge(userinput: str) -> str:
    result = subprocess.run(
        ["bash", str(HERE / "bridge.sh")],
        input=userinput.replace("\n", " "),
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode != 0:
        raise HTTPException(status_code=500, detail=result.stderr.strip())
    return result.stdout.split(" : ")[-1].strip()


@server.get("/")
def health_check():
    return {"status": 200, "message": "All good!!"}


@server.post("/api/tensebots/v0/query")
def query(userinput: str):
    tokens = tok.itokenizer(userinput)
    if not tokens:
        raise HTTPException(status_code=400, detail="No input received")
    return {"status": 200, "tokens": tokens, "intent": pythoncppbridge(userinput)}


if __name__ == "__main__":
    uvicorn.run(server, host="127.0.0.1", port=int(os.environ.get("PORT", 9000)))

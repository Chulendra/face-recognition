"""Load test for POST /recognize.

    pip install locust
    set FACEREC_LOAD_IMAGES=data/samples   (folder of JPEGs from your cameras)
    locust -f loadtest/locustfile.py --host http://localhost:8000 -u 20 -r 5 --run-time 5m --headless

Pass criterion from the plan: p95 and p99 comfortably below 500 ms at the target concurrency.
Locust prints percentiles at the end; the server also logs per-stage timings per request.
"""

import os
import random
from pathlib import Path

from locust import HttpUser, between, task

IMAGE_DIR = Path(os.environ.get("FACEREC_LOAD_IMAGES", "data/samples"))
IMAGES = [p.read_bytes() for p in IMAGE_DIR.glob("*.jp*g")]
if not IMAGES:
    raise SystemExit(f"no JPEGs in {IMAGE_DIR}; set FACEREC_LOAD_IMAGES")


class Camera(HttpUser):
    wait_time = between(0.3, 0.7)   # ~2 FPS per simulated turnstile camera

    @task
    def recognize(self):
        self.client.post("/recognize", files={"image": ("frame.jpg", random.choice(IMAGES), "image/jpeg")})

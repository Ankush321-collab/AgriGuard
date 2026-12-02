"""Agent 3: Apple Leaf Validator.

Validates whether the detected leaf is an Apple leaf (Malus domestica) versus non-apple foliage.
Stage 1: Fast local calibrated ML classifier on 848 handcrafted features.
Stage 2: Multimodal Gemini Vision species confirmation (when GEMINI_API_KEY is configured)
         to catch unseen non-apple species (e.g., Mango, Banana, Strawberry, Citrus, Pear).
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
from pathlib import Path
from typing import Any
import urllib.request
import joblib

from src.agents.state import AgriGuardState

_BINARY_MODEL_CACHE: dict[tuple[str, int], Any] = {}
_VISION_RESULT_CACHE: dict[str, dict[str, Any]] = {}


def _load_binary_model(model_path: Path) -> Any:
    """Cache binary validator model by resolved path and file mtime."""
    resolved = str(model_path.resolve())
    mtime = model_path.stat().st_mtime_ns
    key = (resolved, mtime)
    if key not in _BINARY_MODEL_CACHE:
        _BINARY_MODEL_CACHE[key] = joblib.load(model_path)
    return _BINARY_MODEL_CACHE[key]


def _verify_with_gemini_vision(img_path: str, gemini_key: str) -> dict[str, Any] | None:
    """Verify leaf botanical species with Gemini Vision; returns parsed JSON or None on API failure."""
    path_obj = Path(img_path)
    img_bytes = path_obj.read_bytes()
    img_hash = hashlib.sha256(img_bytes).hexdigest()
    if img_hash in _VISION_RESULT_CACHE:
        return _VISION_RESULT_CACHE[img_hash]

    mime_type, _ = mimetypes.guess_type(img_path)
    if not mime_type or not mime_type.startswith("image/"):
        mime_type = "image/jpeg"
    b64_data = base64.b64encode(img_bytes).decode("utf-8")

    prompt = (
        "You are an expert plant pathologist verifying leaf species for an Apple (Malus domestica) disease diagnostic system. "
        "Examine the leaf morphology (margin serrations, pinnate venation, petiole, ovate/elliptical shape, blade texture). "
        "Note: Apple leaves with severe diseases (apple scab, cedar apple rust, frogeye leaf spot, powdery mildew, alternaria, brown spot, grey spot, mosaic virus) are STILL apple leaves (is_apple_leaf: true). "
        "Only mark is_apple_leaf: false if the plant is clearly a DIFFERENT species (e.g., mango, banana, strawberry, pear, citrus/orange, pineapple, peach, grape, tomato, yucca, etc.). "
        'Respond strictly in JSON: {"is_apple_leaf": bool, "detected_species": str, "confidence": float, "reason": str}'
    )

    body = {
        "contents": [{
            "parts": [
                {"text": prompt},
                {"inline_data": {"mime_type": mime_type, "data": b64_data}},
            ]
        }],
        "generationConfig": {
            "response_mime_type": "application/json",
            "temperature": 0.0,
        },
    }
    body_bytes = json.dumps(body).encode("utf-8")

    candidate_models = [
        "gemini-flash-lite-latest",
        "gemini-flash-latest",
        "gemini-2.5-flash",
    ]

    for model_name in candidate_models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={gemini_key}"
        req = urllib.request.Request(
            url, data=body_bytes, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
                result_text = parsed["candidates"][0]["content"]["parts"][0]["text"]
                spec_data = json.loads(result_text)
                if isinstance(spec_data, dict) and "is_apple_leaf" in spec_data:
                    _VISION_RESULT_CACHE[img_hash] = spec_data
                    return spec_data
        except Exception:
            continue

    return None


def run_apple_validator_agent(state: AgriGuardState) -> AgriGuardState:
    """Classify whether the leaf belongs to an apple tree using local ML + Vision confirmation."""
    trace = state.get("execution_trace", []) + ["Agent 3: Apple Species Validator"]
    img_path = state.get("image_path")

    local_conf: float | None = None
    local_is_apple: bool | None = None

    # 1. Stage 1: Evaluate trained calibrated ML model on 848 handcrafted features
    model_path = Path("models/apple_binary_classifier.joblib")
    if model_path.is_file() and img_path and Path(img_path).is_file():
        try:
            from step1_feature_extraction import image_features
            feat = image_features(img_path)
            if feat is not None:
                model = _load_binary_model(model_path)
                proba = model.predict_proba(feat.reshape(1, -1))[0]
                local_conf = float(proba[1])
                local_is_apple = bool(local_conf >= 0.50)

                # Fast offline rejection for known non-apple leaves
                if not local_is_apple:
                    return {
                        **state,
                        "apple_validator_passed": False,
                        "is_apple_leaf": False,
                        "apple_confidence": local_conf,
                        "apple_validator_reason": (
                            f"Non-apple foliage detected by 848-feature species model "
                            f"(Malus domestica probability: {local_conf*100:.1f}%)."
                        ),
                        "execution_trace": trace,
                    }
        except Exception:
            pass

    # 2. Stage 2: Gemini Vision botanical species confirmation
    # Catches unseen non-apple species (e.g., mango, banana, strawberry) across any angle/background
    from src.agents.agent8_llm_advisory.advisory_agent import _load_env_file
    _load_env_file()
    gemini_key = os.getenv("GEMINI_API_KEY")

    if gemini_key and gemini_key != "your_gemini_api_key_here" and img_path and Path(img_path).is_file():
        spec_data = _verify_with_gemini_vision(str(img_path), gemini_key)
        if spec_data is not None:
            is_apple = bool(spec_data.get("is_apple_leaf", False))
            vision_conf = float(spec_data.get("confidence", 0.90))
            species = str(spec_data.get("detected_species", "Unknown species"))
            reason = str(spec_data.get("reason", ""))

            if not is_apple or vision_conf < 0.60:
                return {
                    **state,
                    "apple_validator_passed": False,
                    "is_apple_leaf": False,
                    "apple_confidence": round(1.0 - vision_conf if not is_apple else vision_conf, 4),
                    "apple_validator_reason": (
                        f"Non-apple foliage detected: {species} "
                        f"(Vision confidence: {vision_conf*100:.1f}%). {reason}"
                    ).strip(),
                    "execution_trace": trace,
                }

            combined_conf = (
                max(local_conf, vision_conf) if local_conf is not None else vision_conf
            )
            return {
                **state,
                "apple_validator_passed": True,
                "is_apple_leaf": True,
                "apple_confidence": combined_conf,
                "apple_validator_reason": None,
                "execution_trace": trace,
            }

    # 3. Graceful fallback when Vision API is unavailable / rate-limited
    if local_is_apple and local_conf is not None:
        return {
            **state,
            "apple_validator_passed": True,
            "is_apple_leaf": True,
            "apple_confidence": local_conf,
            "apple_validator_reason": None,
            "execution_trace": trace,
        }

    return {
        **state,
        "apple_validator_passed": False,
        "is_apple_leaf": False,
        "apple_confidence": 0.0,
        "apple_validator_status": "UNAVAILABLE",
        "apple_validator_reason": (
            "Apple species verification failed: Local model unavailable and Vision verification unreachable."
        ),
        "execution_trace": trace,
    }

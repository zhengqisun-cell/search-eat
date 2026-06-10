"""Derive the semantic priors P(target | container_class) from an LLM and write
them into priors.json, so the robot's world knowledge is genuinely model-derived
(not hand-tuned) and regenerable for any new target/containers.

Container classes are read from scene.xml (the 'obj_<class>' geoms), so the
priors always match the world. Needs a valid OPENAI_API_KEY in the environment.

    python gen_priors.py --target "ice cream"
    python gen_priors.py --target "ice cream" --target "remote"
"""

import argparse
import json
import os
import re

from openai import OpenAI

SCENE = "scene.xml"
OUT = "priors.json"
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")


def scene_classes(path=SCENE):
    """Container classes present in the world (geoms named 'obj_<class>')."""
    text = open(path, encoding="utf-8").read()
    return sorted(set(re.findall(r'name="obj_([A-Za-z0-9_]+)"', text)))


def derive_prior(client, target, classes):
    """Ask the LLM for P(target is in/at each container), as a class->score map."""
    prompt = (
        f"You estimate where a household object is likely to be found.\n"
        f"Target object: {target!r}.\n"
        f"Candidate containers/furniture: {classes}.\n"
        "For each candidate, give the commonsense probability (0..1) that the "
        "target would be found in or on it. These are relative likelihoods and "
        "need not sum to 1. Reply with STRICT JSON mapping each candidate name "
        "to its number."
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    scores = json.loads(resp.choices[0].message.content)
    # keep only known classes, coerce to float, clamp to [0, 1]
    return {c: max(0.0, min(1.0, float(scores[c]))) for c in classes if c in scores}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", action="append", required=True,
                    help="target object (repeatable)")
    args = ap.parse_args()

    classes = scene_classes()
    if not classes:
        raise SystemExit(f"no 'obj_<class>' containers found in {SCENE}")
    print(f"containers: {classes}   model: {MODEL}")

    priors = {}
    if os.path.exists(OUT):
        priors = json.load(open(OUT, encoding="utf-8"))
    priors.setdefault("_comment",
                      "LLM-derived semantic priors P(target | container_class), "
                      "0..1. Regenerate with gen_priors.py.")
    priors.setdefault("_default", 0.15)

    client = OpenAI()
    try:
        for target in args.target:
            scores = derive_prior(client, target, classes)
            priors[target] = scores
            print(f"{target}: "
                  + ", ".join(f"{c}={scores.get(c, 0):.2f}" for c in classes))
    except Exception as e:  # don't clobber priors.json on a failed call
        raise SystemExit(f"LLM call failed ({type(e).__name__}): {str(e)[:200]}\n"
                         "Set a valid OPENAI_API_KEY and retry; priors.json kept.")

    json.dump(priors, open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

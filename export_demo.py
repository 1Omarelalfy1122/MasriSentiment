"""Bundle the fitted TF-IDF model weights into one self-contained offline HTML demo.

Why export to HTML/JS?
- Anyone can open `Sentiment_Demo.html` in a browser with NO Python install,
  NO backend server, NO API key, and NO internet connection.
- Only the bias, IDF values, and linear weights are embedded as JSON,
  so inference runs instantaneously in JavaScript using the exact same dot product.
"""

import json
from pathlib import Path

from predict import load_model


def export():
    """Inject the fitted LR ('word' + 'char') model weights into demo_template.html."""
    model = load_model()
    if model["model"] != "LR" or model["features"] != "both":
        raise ValueError("The browser template expects the two-block logistic model.")

    # Map each feature string -> [idf_value, weight_value] for both word and char blocks.
    offset = 0
    exported_weights = {"bias": model["b"]}
    for block_name, encoder in model["encoder"].transformer_list:
        idf_values = encoder.idf_
        exported_weights[block_name] = {
            token: [float(idf_values[idx]), float(model["w"][idx + offset])]
            for token, idx in encoder.vocabulary_.items()
        }
        offset += len(idf_values)

    assert offset == len(model["w"])

    # Escape "<" so embedded JSON can never accidentally close the <script> tag.
    payload = json.dumps(exported_weights, ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = Path("demo_template.html").read_text(encoding="utf-8")
    Path("Sentiment_Demo.html").write_text(
        template.replace("/*WEIGHTS*/null", payload), encoding="utf-8"
    )


if __name__ == "__main__":
    export()

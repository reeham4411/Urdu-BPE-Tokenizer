"""Harfgosh: plain Gradio chat demo for the Urdu and English models.

    python -m final_project.demo.app                 # http://127.0.0.1:7860
    python -m final_project.demo.app --share         # public link (Gradio tunnel)

All model calls go through final_project/demo/backend.py; this file is only the
interface. The model list comes from final_project/eval/config.json.
"""
import argparse

from final_project.demo import backend

EXAMPLES = ["پاکستان کا دارالحکومت کون سا شہر ہے؟", "What is the capital of Pakistan?",
            "اس جملے کا انگریزی میں ترجمہ کریں: میں کل لاہور جاؤں گا۔",
            "Translate into Urdu: The weather is pleasant today."]


def build():
    import gradio as gr

    models = backend.list_models()
    choices = [(f"{label}  ({hf_id})", key) for key, label, hf_id in models]

    def respond(message, history, model_key, hint, max_new_tokens, repetition_penalty):
        messages = [{"role": m["role"], "content": m["content"]} for m in history
                    if isinstance(m, dict) and isinstance(m.get("content"), str)]
        messages.append({"role": "user", "content": message})
        yield from backend.stream_chat(model_key, messages, hint=hint, max_new_tokens=max_new_tokens,
                                       repetition_penalty=repetition_penalty)

    with gr.Blocks(title="Harfgosh · Urdu and English assistant") as demo:
        gr.Markdown("## Harfgosh <span dir=\"rtl\">حرف گوش</span>: Urdu and English chat\n"
                    "Qwen2.5-0.5B adapted to Urdu. CS 417, LLM-Group-02. Run A was continually pre-trained on Urdu and then instruction tuned; "
                    "run B was only instruction tuned. Small models: answers are often wrong. "
                    "The first message loads the model (about a minute on a CPU).")
        model = gr.Dropdown(choices, value=backend.default_model(), label="Model")
        hint = gr.Radio([("Auto (as in training)", "auto"), ("Reply in Urdu", "ur"), ("Reply in English", "en")],
                        value="auto", label="Reply language")
        with gr.Accordion("Decoding (defaults match the evaluation)", open=False):
            max_tokens = gr.Slider(16, 512, value=backend.DEFAULTS["max_new_tokens"], step=16,
                                   label="Max new tokens")
            penalty = gr.Slider(1.0, 1.5, value=backend.DEFAULTS["repetition_penalty"], step=0.05,
                                label="Repetition penalty")
        gr.ChatInterface(respond, additional_inputs=[model, hint, max_tokens, penalty], examples=None,
                         api_name="chat", fill_height=True)
        gr.Markdown("**Try:** " + " · ".join(EXAMPLES))
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build().queue().launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()

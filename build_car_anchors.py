"""Build the offline CAR anchor bank with a frozen CLIP text encoder."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def dataset_categories(dataset):
    if dataset == "hico":
        from datasets.hico_categories import HICO_INTERACTIONS
        return [" ".join((hoi["action"], hoi["object"])).replace("_", " ")
                for hoi in HICO_INTERACTIONS]
    from datasets.swig_v1_categories import SWIG_INTERACTIONS
    return [hoi["name"].replace("_", " ") for hoi in SWIG_INTERACTIONS]


def generate_descriptions(names, llm_path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(llm_path, local_files_only=True)
    llm = AutoModelForCausalLM.from_pretrained(llm_path, local_files_only=True).to(device).eval()
    instructions = {
        "execution": "Describe observable pose, contact, motion or object state during this action.",
        "confusion": "Describe a decisive visible cue distinguishing it from an easily confused interaction with the same object.",
    }
    descriptions = {}
    for name in names:
        descriptions[name] = {}
        for kind, instruction in instructions.items():
            prompt = f"Interaction: {name}. {instruction} Write one short English sentence."
            if getattr(tokenizer, "chat_template", None):
                prompt = tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                       tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            result = llm.generate(**inputs, max_new_tokens=48, do_sample=False)
            new_tokens = result[0, inputs.input_ids.shape[-1]:]
            descriptions[name][kind] = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return descriptions


@torch.no_grad()
def main(args):
    import clip
    from models.car import residualize_anchors

    if args.descriptions:
        with open(args.descriptions, encoding="utf-8") as stream:
            descriptions = json.load(stream)
    else:
        descriptions = generate_descriptions(dataset_categories(args.dataset), args.llm, args.device)
    if not descriptions or not isinstance(descriptions, dict) or args.batch_size < 1:
        raise ValueError("Provide a nonempty category-to-descriptions mapping and a positive batch size")
    names = list(descriptions)
    if len({name.replace("_", " ") for name in names}) != len(names):
        raise ValueError("Duplicate category labels after normalizing underscores")
    encoder, _ = clip.load(args.clip_model, device=args.device)
    encoder.eval()
    anchors = []
    for start in range(0, len(names), args.batch_size):
        texts = []
        for name in names[start:start + args.batch_size]:
            entry = descriptions[name]
            triplet = (name.replace("_", " "), entry["execution"], entry["confusion"])
            if not all(isinstance(t, str) and t.strip() for t in triplet):
                raise ValueError(f"Empty anchor text for {name}")
            texts.extend(triplet)
        tokens = clip.tokenize(texts, truncate=True).to(args.device)
        encoded = encoder.encode_text(tokens).float().cpu().reshape(len(texts) // 3, 3, -1)
        try:
            anchors.append(residualize_anchors(encoded))
        except ValueError as error:
            raise ValueError(f"Invalid descriptions in batch starting with {names[start]!r}: {error}") from error
    bank = {"version": 1, "dataset": args.dataset, "clip_model": args.clip_model,
            "categories": names, "descriptions": descriptions, "anchors": torch.cat(anchors)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        torch.save(bank, temp_path)
        temp_path.replace(args.output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved {len(names)} residualized CAR anchor triplets to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["hico", "swig"], required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--descriptions", help='JSON mapping category names to {"execution": "...", "confusion": "..."}')
    source.add_argument("--llm", help="Local instruction-tuned causal LM used to generate both descriptions")
    parser.add_argument("--clip_model", default="ViT-B/16")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=24, help="Categories per CLIP batch")
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())

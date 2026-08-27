"""Frozen perception: a 10-class CNN and a vision-language front-end.

The VLM reads one cell crop at a time and renormalises the next-token
distribution over the ten single-token digits. The model class is taken from
the checkpoint's own config so a checkpoint is never loaded into a mismatched
architecture.
"""
import numpy as np

import config


class SyntheticPerception:
    def __init__(self, corrupt_rate=0.12, peak=0.75, wrong_peak=0.55, seed=0):
        self.rng = np.random.default_rng(seed)
        self.corrupt_rate = corrupt_rate
        self.peak = peak
        self.wrong_peak = wrong_peak

    def read_document(self, doc):
        n = doc.n_cells()
        sm = np.zeros((n, 10))
        for cid in range(n):
            t = doc.true_digit(cid)
            base = self.rng.dirichlet(np.ones(10) * 0.4) * 0.25
            p = base.copy()
            if self.rng.random() < self.corrupt_rate:
                wrong = int((t + self.rng.integers(1, 10)) % 10)
                p[wrong] += self.wrong_peak
                p[t] += self.wrong_peak * 0.45
            else:
                p[t] += self.peak
            sm[cid] = p / p.sum()
        return sm


def build_cnn():
    """The 10-class LeNet-style CNN (Paper 1's MNIST_Net, 10-way head)."""
    import torch.nn as nn
    import torch.nn.functional as F

    class MNIST_Net_10class(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 6, 5), nn.MaxPool2d(2, 2), nn.ReLU(),
                nn.Conv2d(6, 16, 5), nn.MaxPool2d(2, 2), nn.ReLU(),
            )
            self.classifier = nn.Sequential(
                nn.Linear(256, 120), nn.ReLU(),
                nn.Linear(120, 84), nn.ReLU(),
                nn.Linear(84, 10),
            )

        def forward(self, x):
            x = self.encoder(x)
            x = x.view(-1, 256)
            return F.softmax(self.classifier(x), dim=1)

    return MNIST_Net_10class()


def get_cnn(weights_path):
    import torch
    model = build_cnn()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.load_state_dict(torch.load(
        weights_path, map_location=device, weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


class CNNPerception:
    """10-class MNIST CNN over rendered document cells."""
    def __init__(self, weights_path):
        self.cnn = get_cnn(weights_path)

    def read_images(self, images):
        import torch
        out = []
        with torch.no_grad():
            for img in images:
                if img.dim() == 3:
                    img = img.unsqueeze(0)
                out.append(self.cnn(img).squeeze(0).numpy())
        return np.array(out)


class VLMPerception:
    """Open VLM as digit reader over the same degraded crops the CNN sees.

    Default model: Qwen/Qwen3-VL-2B-Instruct (fits an RTX 3060 in fp16).
    Pass --vlm-model to run_experiment.py to swap. Batched forward passes,
    no generation, no sampling.
    """

    PROMPT = ("This image shows a single handwritten digit (0-9). It may be "
              "noisy, blurred, or partially occluded. Respond with only the "
              "digit.")

    def __init__(self, model_name=None, batch_size=24, revision=None):
        import torch
        from transformers import AutoProcessor
        self.torch = torch
        model_name = model_name or config.VLM_MODEL
        self.batch_size = batch_size
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        # Load the class the checkpoint names. from_pretrained warns rather
        # than raising on an architecture mismatch, and the auto-class name
        # has changed across transformers releases, so config.architectures
        # is the stable route.
        import transformers
        from transformers import AutoConfig
        # Pin the published model to its exact revision; leave an
        # alternative --vlm-model unpinned unless the caller pins it.
        rev = (config.VLM_REVISION
               if model_name == config.VLM_MODEL else revision)
        cfg = AutoConfig.from_pretrained(model_name, revision=rev)
        arch = (getattr(cfg, "architectures", None) or [None])[0]
        VLM = getattr(transformers, arch, None) if arch else None
        if VLM is None:                      # unusual checkpoint: fall back
            for nm in ("AutoModelForImageTextToText",
                       "AutoModelForVision2Seq"):
                VLM = getattr(transformers, nm, None)
                if VLM is not None:
                    break
        if VLM is None:
            raise RuntimeError(
                f"no loader for {model_name} (arch={arch}, transformers "
                f"{transformers.__version__})")
        self.loaded_with = f"{arch or VLM.__name__} / {getattr(cfg,'model_type','?')}"
        print(f"[VLM] {model_name} -> {self.loaded_with} "
              f"(transformers {transformers.__version__})", flush=True)
        self.model = VLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map=self.device,
            revision=rev)
        bad = [n for n, p in self.model.named_parameters()
               if not torch.isfinite(p).all()]
        if bad:
            raise RuntimeError(f"{model_name}: non-finite weights in "
                               f"{len(bad)} tensors -- checkpoint/class "
                               f"mismatch")
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_name, revision=rev)
        tok = self.processor.tokenizer
        self.digit_ids = []
        for d in range(10):
            ids = set()
            for variant in (str(d), " " + str(d)):
                enc = tok.encode(variant, add_special_tokens=False)
                if len(enc) == 1:
                    ids.add(enc[0])
            if not ids:
                raise RuntimeError(f"digit {d} is not a single token for "
                                   f"{model_name}; choose another model")
            self.digit_ids.append(sorted(ids))
        msgs = [{"role": "user",
                 "content": [{"type": "image"},
                             {"type": "text", "text": self.PROMPT}]}]
        self.chat_text = self.processor.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False)

    def _to_pil(self, img):
        from PIL import Image
        a = img.squeeze().numpy() if hasattr(img, "numpy") else np.asarray(img)
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
        return Image.fromarray(a, mode="L").convert("RGB").resize(
            (224, 224), Image.BILINEAR)

    def read_images(self, images):
        torch = self.torch
        pils = [self._to_pil(im) for im in images]
        out = np.zeros((len(pils), 10))
        with torch.no_grad():
            for lo in range(0, len(pils), self.batch_size):
                chunk = pils[lo:lo + self.batch_size]
                inputs = self.processor(
                    text=[self.chat_text] * len(chunk), images=chunk,
                    return_tensors="pt", padding=True).to(self.device)
                logits = self.model(**inputs).logits[:, -1, :].float()
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                for b in range(len(chunk)):
                    row = np.array([sum(probs[b, i] for i in ids)
                                    for ids in self.digit_ids])
                    out[lo + b] = row / row.sum()
        return out

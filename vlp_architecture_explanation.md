# GFSLT-VLP: Architecture Explanation

## High-Level Overview

This project implements **Gloss-Free Sign Language Translation with Visual-Language Pre-training** (GFSLT-VLP). The key idea is to bypass the need for gloss annotations (intermediate sign-by-sign labels) by pre-training a shared visual-language representation space, then fine-tuning for direct sign video → text translation.

The system has **two stages**:

| Stage | What | Script | Key Model |
|-------|------|--------|-----------|
| **Stage 1** | Visual-Language Pre-training (VLP) | [train_vlp_v2.py](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/train_vlp_v2.py) | [SLRCLIP](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/models.py#L202-L232) + [Text_Decoder](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/models.py#L177-L199) |
| **Stage 2** | Gloss-Free Sign Language Translation | [train_slt.py](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/train_slt.py) | [gloss_free_model](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/models.py#L295-L343) |

---

## Stage 1: Visual-Language Pre-training (VLP)

Stage 1 trains **two objectives simultaneously** to align sign video features with text features. This is where the **"two heads"** come into play.

### The Two Heads

The term "head" refers to **projection heads** — small neural network layers that transform encoder outputs into a specific representation space. There are two distinct heads serving two different purposes:

---

### Head 1: Contrastive Alignment Head (CLIP-style)

> **Purpose**: Project video and text features into a **shared embedding space** so matching video-text pairs are close together and non-matching pairs are far apart.

This head lives inside both [TextCLIP](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/models.py#L138-L149) and [ImageCLIP](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/models.py#L151-L175):

```python
# models.py line 132-136
def make_head(inplanes, planes, head_type):
    if head_type == 'linear':
        return nn.Linear(inplanes, planes, bias=False)  # ← a linear projection
    else:
        return nn.Identity()  # ← pass-through (no transformation)
```

#### In TextCLIP (line 144):
```python
self.lm_head = make_head(inplanes, planes, head_type)  # head_type='identy' → nn.Identity()
```
The text encoder (MBart encoder) produces `txt_logits`. The head extracts the **EOS token representation** (the token with the highest ID, which is the EOS position) and optionally projects it. With `head_type='identy'`, it's a pass-through — the raw MBart hidden state is used directly.

#### In ImageCLIP (line 160):
```python
self.lm_head = make_head(inplanes, planes, head_type)  # head_type='linear' → nn.Linear
```
The visual encoder processes video frames through ResNet → Temporal Conv → MBart Encoder, prepends a **CLS token**, and the head **linearly projects** the CLS token's output into the shared embedding space.

#### How Contrastive Learning Works

In [SLRCLIP.forward()](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/models.py#L217-L232):

```python
image_features = self.model_images(src_input)   # CLS token → linear head → vector
text_features, _ = self.model_txt(tgt_input)     # EOS token → identity head → vector

# L2 normalize both
image_features = image_features / image_features.norm(dim=-1, keepdim=True)
text_features = text_features / text_features.norm(dim=-1, keepdim=True)

# Compute NxN similarity matrix
logit_scale = self.logit_scale.exp()  # learnable temperature
logits_per_image = logit_scale * image_features @ text_features.t()
logits_per_text  = logit_scale * text_features @ image_features.t()
```

The loss is a symmetric **KL-divergence** ([KLLoss](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/utils.py#L333-L353)) between the similarity matrix and the identity matrix (ground truth = diagonal):

```python
# train_vlp_v2.py lines 356-359
logits_per_image, logits_per_text, ground_truth = model(src_input, tgt_input)
loss_imgs  = loss_img(logits_per_image, ground_truth)   # image→text direction
loss_texts = loss_txt(logits_per_text, ground_truth)     # text→image direction
total_loss = (loss_imgs + loss_texts) / 2.               # symmetric loss (𝓛_c)
```

This is the **𝓛_c (contrastive loss)** shown in the diagram. It produces the NxN similarity matrix you see in the figure with I₁T₁, I₁T₂, ... IₙTₙ entries.

---

### Head 2: Masked Language Modeling Head (Text Decoder)

> **Purpose**: Reconstruct **masked/corrupted sentences** from the text encoder's output, forcing the text encoder to learn rich contextual representations.

This head is the entire [Text_Decoder](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/models.py#L177-L199) module:

```python
class Text_Decoder(nn.Module):
    def __init__(self, config):
        self.text_decoder = MBartForConditionalGeneration(...).get_decoder()
        self.lm_head = MBartForConditionalGeneration(...).get_output_embeddings()
        # bias for final logits
        self.register_buffer("final_logits_bias", ...)

    def forward(self, tgt_input, masked_tgt_input, model_txt):
        with torch.no_grad():  # ← frozen text encoder (no gradient)
            _, encoder_hidden_states = model_txt(masked_tgt_input)

        decoder_input_ids = shift_tokens_right(tgt_input['input_ids'], ...)
        decoder_out = self.text_decoder(
            input_ids=decoder_input_ids,
            encoder_hidden_states=encoder_hidden_states,  # from masked input
            ...
        )
        lm_logits = self.lm_head(decoder_out[0]) + self.final_logits_bias
        return lm_logits
```

#### The flow:

```
"an den [Mask] ist es windig"  →  Text Encoder (ψ_TE)  →  encoder_hidden_states
                                                               ↓
"an den küsten ist es windig"  →  shift_tokens_right    →  Text Decoder (ψ_TD)  →  "an den küsten ist es windig"
                                                                                        (restored sentence)
```

The loss is standard **cross-entropy** between predicted tokens and the original (unmasked) sentence:

```python
# train_vlp_v2.py lines 363-368
lm_logits = TD_train_dict['text_decoder'](tgt_input, masked_tgt_input, model.module.model_txt)
masked_lm_loss = loss_fct(lm_logits.view(-1, ...), tgt_input['input_ids'].view(-1))
```

This is the **𝓛_c (text reconstruction loss)** in the upper-left of the diagram. The masking/noise injection is done by [NoiseInjecting()](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/utils.py#L263-L300).

> [!IMPORTANT]
> The Text Decoder trains with a **separate optimizer** (`optimizer_td`) and **separate LR scheduler** (`lr_scheduler_td`), and only updates every 5 steps (`if step % 5 == 0`). The text encoder gradients are **frozen** (`torch.no_grad()`) during this loss — only the decoder learns to reconstruct.

---

## Summary: The Two-Head Architecture in Stage 1

```mermaid
graph TD
    subgraph "Head 1: Contrastive Head"
        V["Sign Videos V₁...Vₙ"] --> FE["FeatureExtracter<br/>(ResNet18 + TemporalConv)"]
        FE --> VE["Visual Encoder<br/>(MBart Encoder + CLS token)"]
        VE --> LH1["lm_head<br/>(nn.Linear)"]
        LH1 --> IF["Image Features I₁...Iₙ"]

        T["Normal Sentences"] --> TE["Text Encoder<br/>(MBart Encoder)"]
        TE --> LH2["lm_head<br/>(nn.Identity)"]
        LH2 --> TF["Text Features T₁...Tₙ"]

        IF --> SIM["NxN Similarity Matrix"]
        TF --> SIM
        SIM --> LC["𝓛_c Contrastive Loss"]
    end

    subgraph "Head 2: Text Reconstruction Head"
        MT["Masked Sentences"] --> TE2["Text Encoder<br/>(frozen, no grad)"]
        TE2 --> TD["Text Decoder<br/>(MBart Decoder)"]
        TD --> LMH["lm_head<br/>(output embeddings)"]
        LMH --> RS["Restored Sentences"]
        RS --> LR["𝓛_r Reconstruction Loss"]
    end
```

| Aspect | Head 1 (Contrastive) | Head 2 (Reconstruction) |
|--------|---------------------|------------------------|
| **Module** | `SLRCLIP.model_txt.lm_head` + `SLRCLIP.model_images.lm_head` | `Text_Decoder.lm_head` |
| **Type** | Linear projection / Identity | MBart output embeddings |
| **Purpose** | Align video & text in shared space | Reconstruct masked sentences |
| **Loss** | KL-divergence (symmetric) | Cross-entropy |
| **Optimizer** | Main optimizer | Separate `optimizer_td` |
| **Update freq** | Every step | Every 5 steps |

---

## Stage 2: Gloss-Free Sign Language Translation

After Stage 1 pre-trains the Visual Encoder and Text Decoder, their weights are **inherited** (transferred) to Stage 2's [gloss_free_model](file:///d:/project/Python/Grad_V2/GFSLT-VLP-main/models.py#L295-L343):

```
Pre-trained Visual Encoder (ψ_VE)  →  gloss_free_model.backbone + mbart.get_encoder()
Pre-trained Text Decoder (ψ_TD)    →  gloss_free_model.mbart.get_decoder()
```

The Stage 2 model is a straightforward **encoder-decoder**:

```python
class gloss_free_model(nn.Module):
    def forward(self, src_input, tgt_input):
        # Encode sign video
        frames_feature = self.backbone(src_input)    # ResNet + TemporalConv
        inputs_embeds = self.sign_emb(frames_feature) # optional projection
        inputs_embeds = self.embed_scale * inputs_embeds

        # Decode to text (standard seq2seq with teacher forcing)
        out = self.mbart(
            inputs_embeds=inputs_embeds,
            labels=tgt_input['input_ids'],  # target sentence
            ...
        )
        return out['logits']
```

This is trained end-to-end with cross-entropy loss (𝓛_g), directly translating sign video frames to spoken-language sentences **without any gloss intermediate**.

---

## Key Takeaway

The **"two heads"** in Stage 1 are not two heads on the same encoder, but rather two separate projection/output heads serving two complementary pre-training objectives:

1. **Contrastive head** (`make_head` → `nn.Linear` / `nn.Identity`): Aligns video and text embeddings via CLIP-style contrastive learning
2. **Reconstruction head** (`Text_Decoder.lm_head` → MBart output embeddings): Forces the text encoder to produce meaningful representations by reconstructing corrupted text

Together, they produce a visual encoder and text decoder that are well-initialized for the downstream gloss-free translation task in Stage 2.

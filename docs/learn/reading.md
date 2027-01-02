# Reading alongside the labs

These are optional detours. Each one gives you something concrete to look for in another implementation or experiment, then a question to bring back to Hemax.

## Chapters 1 and 2 · Follow a gradient

- [Zero to Hero](https://karpathy.ai/zero-to-hero.html) builds intuition by growing a network from small parts. Draw the graph for the squared error in chapter 1. Where does the same number appear twice?
- [micrograd](https://github.com/karpathy/micrograd) makes scalar backward rules visible. Find where two incoming gradients meet in [Hemax](../../core/autodiff.blood).
- [tinygrad](https://github.com/tinygrad/tinygrad) gives a short example of lazy tensor operations. At what point in the Hemax runner do you first have a numerical result?
- [llm.c](https://github.com/karpathy/llm.c) pairs forward and backward routines with checks against a reference. Which two numbers would you compare first if a weight update disagreed?

## Chapters 3 and 4 · Change what a token can see

- [minbpe](https://github.com/karpathy/minbpe) lets you follow a byte-pair merge. If `dot dash` became one token, which position would predict red?
- [lamo](https://github.com/galtay/lamo) links attention expressed as tensor contractions and as a library operation. Draw the axes eliminated by the two contractions in [Hemax attention](../../core/layers.blood).
- [nano-llama-flash](https://github.com/AmineDiro/nano-llama-flash) and its [FlashAttention walkthrough](https://aminediro.com/posts/flash_attn/) offer a kernel project. What output and gradient checks would you require before timing a tiled version of chapter 4?
- [seemore](https://huggingface.co/blog/AviSoori1x/seemore-vision-language-model) connects a vision encoder and a language decoder. Which attention mask would you choose for patches in an image presented before the question?
- [tiny-diffusion](https://github.com/nathan-barry/tiny-diffusion) changes the prediction task on character data. Compare how many positions carry loss per update when reconstructing masked characters and when predicting the next character.

## Chapters 5 and 6 · Read a complete training loop

- [minGPT](https://github.com/karpathy/minGPT) separates model, data and trainer. [nanoGPT](https://github.com/karpathy/nanoGPT) makes a small run easy to change. Locate the shift between inputs and labels, then check who performs that shift in Hemax.
- [nanoGPT-jax](https://github.com/cgarciae/nanoGPT-jax) and [gpt-jax](https://github.com/jenkspt/gpt-jax) offer two JAX code paths. Follow a batch from slicing to a loss and identify which state crosses a step boundary.
- [NanoDO](https://github.com/google-deepmind/nanodo) gives intermediate arrays names that include their dimensions. Try that convention on the two residual additions in chapter 5.
- [femtoGPT](https://github.com/keyvank/femtoGPT) supports training and inference in Rust. [llama2.rs](https://github.com/srush/llama2.rs) focuses on inference. Which parts of a training checkpoint does generation need?
- [nanochat](https://github.com/karpathy/nanochat) follows the model through multiple training stages. Compare [reward training and preference pairs](preferences.md). After a [Hemax fine-tuning run](../TRAINING.md#extend-context-and-fine-tune), how would you test whether the model still remembers an earlier task?
- [tinyserve](https://github.com/priyammaz/tinyserve) examines serving and key/value caches. Try adding `--no-kv-cache` to a generation command. Which result should stay the same? How many new tokens would you need to study cache reuse?

## Chapters 7 and 8 · Decide what to measure

- [The MoE training handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) starts from a dense control and explores routing and shared experts. What would you hold fixed when removing the shared branch?
- [The architecture comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) separates attention and expert choices across models. Pick a model and add a column to the table in chapter 8. Which choices could you test independently?
- [The Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) connects a model's intended use to the training plan. [The tuning playbook](https://github.com/google-research/tuning_playbook) discusses how to design the next trial. What decision would change if the trial succeeded?
- [The distributed training guide](https://github.com/LambdaLabsML/distributed-training-guide/blob/main/README.md) builds from a single device to several workers. [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) examines memory and communication. Which tensors in `plan --explain` would each worker need?
- [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) teaches estimates of compute and data movement. [Alex Zhang's efficiency survey](https://alexzhang13.github.io/blog/2024/efficient-dl/) gives historical context. Which resource would you expect to limit a batch of two tokens per expert, and how would you check?

---

[← Beyond copying](preferences.md) · [Course](README.md)

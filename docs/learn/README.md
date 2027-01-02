# Teach a transformer to remember one word

```text
red  dot dash ?  →  red
blue dot dash ?  →  blue
```

Cover the first word with your finger. How well can you do now?

Train two small language models to answer both prompts. Then erase the clue and measure what a model can still learn. Along the way you'll explain why a mixture of experts (MoE) makes **twenty expert selections** in a validation batch with **two answers**.

Every computation runs on a CPU using Hemax. You can work through the first example with pencil and paper. You'll need multiplication, averages and a terminal for the labs. We'll introduce gradients, tensors and the [Blood programming language](https://blood-lang.org/) as we use them.

## Pick a starting point

- **First neural network?** Start with [one weight](one-weight.md). Predict the answer to each exercise before you expand its check. If setup takes time, use the worked numbers for the first four chapters.
- **Coming from PyTorch?** Run [the weight update](one-weight.md#run-one-update), check the [order of axes](attention.md#read-a-head) and go to [the block](transformer.md). Look for the explicit return value of `grad` and the separate optimizer buffers.
- **Coming from JAX?** [Run one update](one-weight.md#run-one-update), inspect [the trace](one-weight.md#where-the-gradient-lives) and [follow the optimizer state](transformer.md#follow-the-state). Compare the two models on exactly the same [token rows](words.md#which-position-gets-the-credit).

## Contents

| Chapter | Question | Try it |
| --- | --- | --- |
| 1. [One weight](one-weight.md) | How does a mistake change a parameter? | Take a step so large that the error grows. |
| 2. [A neural network](network.md) | What can a hidden layer do? | Make two inputs collide, then separate them with a gate. |
| 3. [Predict a word](words.md) | Which score should go up? | Turn a one-in-six guess into a one-in-two guess. |
| 4. [Causal attention](attention.md) | Can the question mark see the answer? | Change the future and shrink the attention window. |
| 5. [A transformer](transformer.md) | How do the pieces fit into one decoder block? | Reconstruct its parameter count from the shapes. |
| 6. [Train on the puzzle](training.md) | Did the model use the first word? | Generate both answers and train a control with the clue erased. |
| 7. [Route a token](routing.md) | Who computes the answer? | Check a weighted mixture, then audit a trained MoE. |
| 8. [Compare and scale](scale.md) | Would routing save time at equal active width? | Count work, run a tiny DeepSeek model and design a fair test. |
| 9. [Beyond copying](preferences.md) · optional | Can a model learn from feedback? | Give the MoE rewards or preference pairs and check what the metrics mean. |

The [reading guide](reading.md) pairs other implementations and playbooks with specific questions from the labs.

## Set up once

Use a Linux x86-64 machine for this course. You'll need a network connection for the tools and CPU plugin. The exercises run locally with no GPU, Python environment, external dataset or pretrained weights.

Open a terminal in the Hemax checkout that contains this course. Run the commands from the repository root, where you can see `workspace.blood` and `examples/learn/`. Work in one Bash session. The labs use `out/learn/` and replace their own files on reruns.

<details>
<summary>First time using Blood? Install the tools on Ubuntu 24.04</summary>

Install Bash, Git, Clang 18, [the build tools](../PJRT.md#build-and-run-on-linux-x86-64) and `jq`, a command that selects fields in a JSON report.

```bash
sudo apt install bash git build-essential clang-18 curl tar coreutils util-linux jq
```

Download [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28). Keep the compiler next to its standard library. These commands use the archive and checksum from [Hemax's build workflow](../../.github/actions/blood/action.yml). Extract the archive only if the checksum passes.

```bash
mkdir -p out/learn/blood
curl -fL https://github.com/anomalyco/blood/releases/download/v0.0.28/blood-0.0.28-linux-x86_64.tar.gz \
  -o out/learn/blood.tgz
echo '6722f48ec0407017595c0539682077132385607710f1657e3766884a6483365b  out/learn/blood.tgz' |
  sha256sum --check - && tar -xzf out/learn/blood.tgz -C out/learn/blood
```

In each new terminal, run the next commands from the repository root. Check for Blood 0.0.28 and Clang 18.

```bash
export PATH="$PWD/out/learn/blood:/usr/lib/llvm-18/bin:$PATH"
blood --version
clang --version
```

</details>

With the tools installed, build the trainer and generate the tiny dataset.

```sh
blood build hemax.main --release -o hemax
./scripts/pjrt/build_native.sh .pjrt
./hemax doctor .pjrt
bash examples/learn/data.sh
```

The build makes the `hemax` executable. PJRT is the interface Hemax uses to run compiled computations on a device. Look for `hemax doctor: OK` and `cpu: usable`. The last command writes the training and validation examples. Check the first calculation with the following command.

```sh
./hemax probe lesson .pjrt step '[1]'
```

Look for `gradient = [-8.0]`. If `lesson` is unknown, check the checkout and rebuild `./hemax`. If the plugin fails to load, check `.pjrt/pjrt_cpu.so` and follow the [CPU installation checks](../PJRT.md). If a recipe reports a missing file, rerun the data command above.

Run shell commands in your terminal. Read Blood excerpts alongside the linked source. Open a **Hint** if you get stuck or a **Check** to compare your reasoning.

[Start with one weight →](one-weight.md)

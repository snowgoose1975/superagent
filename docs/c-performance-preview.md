# Module C performance preview

This development branch starts from published release `cf63cfe`. The school
LLM and deterministic rule planner can select `cpu_image_cnn` for eligible
small image tensors when the optional CPU runtime is installed. The classifier
is trained from scratch. No task name or downloaded model weights are used.

| Development comparison | Training / validation rows | Accuracy |
| --- | ---: | ---: |
| Published image ensemble, same prepared CIFAR-10 split | 40,000 / 10,000 | 69.87% |
| Independent scratch CNN pilot, same full split | 40,000 / 10,000 | 82.98% |
| Integrated C worker and D evaluator, same full split | 40,000 / 10,000 | 83.63% |
| Digits grayscale, original flatten + LR | 1,347 / 450 | 96.22% |
| Digits grayscale, optional CPU CNN | 1,347 / 450 | 97.56% |

The integrated comparison used seed 42, 12 epochs, learning rate 0.0025,
`shift_pixels=2`, and CPU PyTorch 2.11.0. On this WSL host it took about four
minutes and saved a roughly 481 kB model. The Digits check used the same seed
and the default `shift_pixels=0`. No official test partition or live school
API was used for the comparison. These are validation results, not independent
test results. The previously published CIFAR-10 test accuracy remains 70.06%.

Codex designed the experiments and independently reviewed the code. The
user-configured DeepSeek, accessed through Claude Code CLI, challenged the
runtime and persistence assumptions and implemented both candidate drafts.
Its dependency-free random patch transform was held out of this branch:
on an identical 12,000 / 3,000 split, the transform with LR scored 45.27%,
while gradient features with the same LR scored 57.57%. A follow-up DeepSeek
review advised an independently locked check before any broad performance
claim, especially since the positive RGB run opted into translation.

The next performance gate is an independent image task or a sealed evaluation
after freezing the chosen candidate. Continue using validation for all model,
pipeline and augmentation choices. [Reproduction and requirements](cpu-image-cnn.md).

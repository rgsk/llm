# Roadmap

## Syllabus (simplest first)

1. **The residual stream is a sum.** Every layer adds to one shared vector, so the final logits are
   the sum of each layer's contributions. This one idea makes everything else possible.
   *([01_residual.ipynb](01_residual.ipynb), done)*
2. **Logit lens.** Unembed the residual stream after each layer: at what depth does the model
   "know" the next token?
   *([02_logit_lens.ipynb](02_logit_lens.ipynb): part 1 one-prompt reading, done; part 2
   stats over many positions, done, with
   [02a_lens_stats.ipynb](02a_lens_stats.ipynb) taking `lens_stats` apart step by step, KL from scratch; part 3 where the lens fails (3a temperature, 3b tuned lens), in review, with
   [02b_temperature.ipynb](02b_temperature.ipynb): temperature from scratch, and why `embed`'s best T
   is no better than uniform)*
3. **Direct logit attribution.** Because of the sum, you can split one logit into per-layer and
   per-head contributions and ask which head pushed " Lily" up.
4. **Reading attention patterns.** Find heads that attend to the previous token, the first token,
   or the same word.
5. **Induction heads.** Feed a random sequence repeated twice. Loss on the second copy drops
   sharply, and you find the head pair that copies.
6. **Ablation.** Zero out a head and measure the loss change. This is the first causal test;
   everything before it is correlation.
7. **Activation patching.** Run a clean and a corrupted prompt, swap one activation, and see which
   position and layer carries the information.
8. **Linear probes.** Is a feature (e.g. "inside a quote", "character is female") linearly readable
   from the residual stream?
9. **Superposition.** A toy model with more features than dimensions, showing why single neurons
   are messy.
10. **Sparse autoencoders.** Pull clean features back out of the superposed residual stream.
11. **Capstone.** Use lectures 4–7 to explain the reverse-SFT "first letter" behavior.

Lectures 1–8 are cheap inference on a model you already have. Lectures 9–10 involve small training
runs of a few minutes.

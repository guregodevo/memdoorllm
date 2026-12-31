// deepseek41/testdata/logits.cpp: llama.cpp's logits for a list of tokens,
// as the reference memdoorllm's forward is held to.
//
//   logits MODEL.gguf OUT.f32 CHUNK TOKEN...
//
// The tokens are decoded CHUNK at a time (0: all at once) on the CPU, one
// thread, in f32 throughout (see below), and every position's logits are written as little-endian f32,
// [tokens, vocabulary].
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s MODEL.gguf OUT.f32 CHUNK TOKEN...\n", argv[0]);
        return 2;
    }
    const int chunk_arg = atoi(argv[3]);
    std::vector<llama_token> tokens;
    for (int i = 4; i < argc; i++) {
        tokens.push_back(atoi(argv[i]));
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = 256;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    // The model's arithmetic in f32: the cached keys as computed, not
    // rounded to f16, and the attention as plain ops, not ggml's fused
    // kernel, which computes in f16 on the CPU whatever the cache's type
    // (it moved these logits by 2e-3). A cache's type and a fused kernel
    // are choices made on top of the arithmetic.
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int n = (int) tokens.size();
    const int chunk = chunk_arg > 0 ? chunk_arg : n;

    FILE * out = fopen(argv[2], "wb");
    if (!out) {
        return 1;
    }
    for (int at = 0; at < n; at += chunk) {
        const int m = at + chunk < n ? chunk : n - at;
        llama_batch batch = llama_batch_init(m, 0, 1);
        for (int i = 0; i < m; i++) {
            batch.token[i] = tokens[at + i];
            batch.pos[i] = at + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        batch.n_tokens = m;
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "decode failed at token %d\n", at);
            return 1;
        }
        for (int i = 0; i < m; i++) {
            fwrite(llama_get_logits_ith(ctx, i), sizeof(float), n_vocab, out);
        }
        llama_batch_free(batch);
    }
    fclose(out);
    fprintf(stderr, "%d tokens, vocabulary %d, %d at a time\n", n, n_vocab, chunk);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

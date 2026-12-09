/* step-shootout C ABI over libmlx.so imported functions. */
#ifndef MLX_STEP_H
#define MLX_STEP_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct mlx_step mlx_step_t;

/* Import prefill + step graphs and seed the decode with the whitespace-
 * separated int32 ids in prompt_ids_path. Runs prefill once at open.
 * Returns NULL on error (mlx_step_err). */
mlx_step_t* mlx_step_open(const char* prefill_path, const char* step_path,
                          const char* prompt_ids_path);

/* Greedy next token. First call returns the token from prefill logits;
 * later calls run step(last_tok, *state). Writes id to *next_id.
 * Returns 0 on success, nonzero on graph error. */
int mlx_step_token(mlx_step_t* s, int32_t* next_id);

void mlx_step_close(mlx_step_t* s);
const char* mlx_step_err(void);

#ifdef __cplusplus
}
#endif
#endif
